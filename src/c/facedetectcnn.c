#include "facedetectcnn.h"
#include <math.h>
#include <stdlib.h>

typedef struct NormalizedBBox_
{
    float xmin;
    float ymin;
    float xmax;
    float ymax;
    float lm[10];
} NormalizedBBox;

void* myAlloc(size_t size) {
    char *ptr, *ptr0;
    ptr0 = (char*)malloc(
        (size_t)(size + _MALLOC_ALIGN * ((size >= 4096) + 1L) + sizeof(char*)));

    if (!ptr0)
        return 0;

    // align the pointer
    ptr = (char*)(((size_t)(ptr0 + sizeof(char*) + 1) + _MALLOC_ALIGN - 1) & ~(size_t)(_MALLOC_ALIGN - 1));
    *(char**)(ptr - sizeof(char*)) = ptr0;

    return ptr;
}

void myFree_(void* ptr) {
    // Pointer must be aligned by _MALLOC_ALIGN
    if (ptr) {
        if (((size_t)ptr & (_MALLOC_ALIGN - 1)) != 0)
            return;
        free(*((char**)ptr - 1));
    }
}

CDataBlob setDataFrom3x3S2P1to1x1S1P0FromImage(const unsigned char* inputData, int imgWidth, int imgHeight,
                                               int imgChannels, int imgWidthStep, int padDivisor) {
    if (imgChannels != 3) {
        fprintf(stderr, "%s: The input image must be a 3-channel RGB image.", __FUNCTION__);
        exit(1);
    }
    if (padDivisor != 32) {
        fprintf(stderr, "%s: This version need pad of 32", __FUNCTION__);
        exit(1);
    }
    int rows = ((imgHeight - 1) / padDivisor + 1) * padDivisor / 2;
    int cols = ((imgWidth - 1) / padDivisor + 1) * padDivisor / 2;
    int channels = 32;
    CDataBlob outBlob;
    CDataBlob_init(&outBlob, rows, cols, channels);

#if defined(_OPENMP)
#pragma omp parallel for
#endif
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            float* pData = CDataBlob_ptr(&outBlob, r, c);
            for (int fy = -1; fy <= 1; fy++) {
                int srcy = r * 2 + fy;

                if (srcy < 0 || srcy >= imgHeight) //out of the range of the image
                    continue;

                for (int fx = -1; fx <= 1; fx++) {
                    int srcx = c * 2 + fx;

                    if (srcx < 0 || srcx >= imgWidth) //out of the range of the image
                        continue;

                    const unsigned char* pImgData = inputData + (size_t)imgWidthStep * srcy + imgChannels * srcx;

                    int output_channel_offset = ((fy + 1) * 3 + fx + 1); //3x3 filters, 3-channel image
                    pData[output_channel_offset * imgChannels] = pImgData[0];
                    pData[output_channel_offset * imgChannels + 1] = pImgData[1];
                    pData[output_channel_offset * imgChannels + 2] = pImgData[2];
                }
            }
        }
    }
    return outBlob;
}

//p1 and p2 must be 512-bit aligned (16 float numbers)
inline float dotProduct(const float* p1, const float* p2, int num) {
    float sum = 0.f;

#if defined(_ENABLE_AVX512)
    __m512 a_float_x16, b_float_x16;
    __m512 sum_float_x16 = _mm512_setzero_ps();
    for (int i = 0; i < num; i += 16)
    {
        a_float_x16 = _mm512_load_ps(p1 + i);
        b_float_x16 = _mm512_load_ps(p2 + i);
        sum_float_x16 = _mm512_add_ps(sum_float_x16, _mm512_mul_ps(a_float_x16, b_float_x16));
    }
    sum = _mm512_reduce_add_ps(sum_float_x16);
#elif defined(_ENABLE_AVX2)
    __m256 a_float_x8, b_float_x8;
    __m256 sum_float_x8 = _mm256_setzero_ps();
    for (int i = 0; i < num; i += 8) {
        a_float_x8 = _mm256_load_ps(p1 + i);
        b_float_x8 = _mm256_load_ps(p2 + i);
        sum_float_x8 = _mm256_add_ps(sum_float_x8, _mm256_mul_ps(a_float_x8, b_float_x8));
    }
    sum_float_x8 = _mm256_hadd_ps(sum_float_x8, sum_float_x8);
    sum_float_x8 = _mm256_hadd_ps(sum_float_x8, sum_float_x8);
    sum = ((float*)&sum_float_x8)[0] + ((float*)&sum_float_x8)[4];
#elif defined(_ENABLE_NEON)
    float32x4_t a_float_x4, b_float_x4;
    float32x4_t sum_float_x4;
    sum_float_x4 = vdupq_n_f32(0);
    for (int i = 0; i < num; i+=4)
    {
        a_float_x4 = vld1q_f32(p1 + i);
        b_float_x4 = vld1q_f32(p2 + i);
        sum_float_x4 = vaddq_f32(sum_float_x4, vmulq_f32(a_float_x4, b_float_x4));
    }
    sum += vgetq_lane_f32(sum_float_x4, 0);
    sum += vgetq_lane_f32(sum_float_x4, 1);
    sum += vgetq_lane_f32(sum_float_x4, 2);
    sum += vgetq_lane_f32(sum_float_x4, 3);
#else
    for(int i = 0; i < num; i++)
    {
        sum += (p1[i] * p2[i]);
    }
#endif

    return sum;
}

inline int vecMulAdd(const float* p1, const float* p2, float* p3, int num) {
#if defined(_ENABLE_AVX512)
    __m512 a_float_x16, b_float_x16, c_float_x16;
    for (int i = 0; i < num; i += 16)
    {
        a_float_x16 = _mm512_load_ps(p1 + i);
        b_float_x16 = _mm512_load_ps(p2 + i);
        c_float_x16 = _mm512_load_ps(p3 + i);
        c_float_x16 = _mm512_add_ps(c_float_x16, _mm512_mul_ps(a_float_x16, b_float_x16));
        _mm512_store_ps(p3 + i, c_float_x16);
    }
#elif defined(_ENABLE_AVX2)
    __m256 a_float_x8, b_float_x8, c_float_x8;
    for (int i = 0; i < num; i += 8) {
        a_float_x8 = _mm256_load_ps(p1 + i);
        b_float_x8 = _mm256_load_ps(p2 + i);
        c_float_x8 = _mm256_load_ps(p3 + i);
        c_float_x8 = _mm256_add_ps(c_float_x8, _mm256_mul_ps(a_float_x8, b_float_x8));
        _mm256_store_ps(p3 + i, c_float_x8);
    }
#elif defined(_ENABLE_NEON)
    float32x4_t a_float_x4, b_float_x4, c_float_x4;
    for (int i = 0; i < num; i+=4)
    {
        a_float_x4 = vld1q_f32(p1 + i);
        b_float_x4 = vld1q_f32(p2 + i);
        c_float_x4 = vld1q_f32(p3 + i);
        c_float_x4 = vaddq_f32(c_float_x4, vmulq_f32(a_float_x4, b_float_x4));
        vst1q_f32(p3 + i, c_float_x4);
    }
#else
    for(int i = 0; i < num; i++)
        p3[i] += (p1[i] * p2[i]);
#endif

    return 1;
}

inline int vecAdd(const float* p1, float* p2, int num) {
#if defined(_ENABLE_AVX512)
    __m512 a_float_x16, b_float_x16;
    for (int i = 0; i < num; i += 16)
    {
        a_float_x16 = _mm512_load_ps(p1 + i);
        b_float_x16 = _mm512_load_ps(p2 + i);
        b_float_x16 = _mm512_add_ps(a_float_x16, b_float_x16);
        _mm512_store_ps(p2 + i, b_float_x16);
    }
#elif defined(_ENABLE_AVX2)
    __m256 a_float_x8, b_float_x8;
    for (int i = 0; i < num; i += 8) {
        a_float_x8 = _mm256_load_ps(p1 + i);
        b_float_x8 = _mm256_load_ps(p2 + i);
        b_float_x8 = _mm256_add_ps(a_float_x8, b_float_x8);
        _mm256_store_ps(p2 + i, b_float_x8);
    }
#elif defined(_ENABLE_NEON)
    float32x4_t a_float_x4, b_float_x4, c_float_x4;
    for (int i = 0; i < num; i+=4)
    {
        a_float_x4 = vld1q_f32(p1 + i);
        b_float_x4 = vld1q_f32(p2 + i);
        c_float_x4 = vaddq_f32(a_float_x4, b_float_x4);
        vst1q_f32(p2 + i, c_float_x4);
    }
#else
    for(int i = 0; i < num; i++)
    {
        p2[i] += p1[i];
    }
#endif
    return 1;
}

inline int vecAdd2(const float* p1, const float* p2, float* p3, int num) {
#if defined(_ENABLE_AVX512)
    __m512 a_float_x16, b_float_x16;
    for (int i = 0; i < num; i += 16)
    {
        a_float_x16 = _mm512_load_ps(p1 + i);
        b_float_x16 = _mm512_load_ps(p2 + i);
        b_float_x16 = _mm512_add_ps(a_float_x16, b_float_x16);
        _mm512_store_ps(p3 + i, b_float_x16);
    }
#elif defined(_ENABLE_AVX2)
    __m256 a_float_x8, b_float_x8;
    for (int i = 0; i < num; i += 8) {
        a_float_x8 = _mm256_load_ps(p1 + i);
        b_float_x8 = _mm256_load_ps(p2 + i);
        b_float_x8 = _mm256_add_ps(a_float_x8, b_float_x8);
        _mm256_store_ps(p3 + i, b_float_x8);
    }
#elif defined(_ENABLE_NEON)
    float32x4_t a_float_x4, b_float_x4, c_float_x4;
    for (int i = 0; i < num; i+=4)
    {
        a_float_x4 = vld1q_f32(p1 + i);
        b_float_x4 = vld1q_f32(p2 + i);
        c_float_x4 = vaddq_f32(a_float_x4, b_float_x4);
        vst1q_f32(p3 + i, c_float_x4);
    }
#else
    for(int i = 0; i < num; i++)
    {
        p3[i] = p1[i] + p2[i];
    }
#endif
    return 1;
}

int convolution_1x1pointwise(const CDataBlob* inputData, const Filters* filters, CDataBlob* outputData) {
#if defined(_OPENMP)
#pragma omp parallel for
#endif
    for (int row = 0; row < outputData->rows; row++) {
        for (int col = 0; col < outputData->cols; col++) {
            float* pOut = CDataBlob_ptr(outputData, row, col);
            const float* pIn = CDataBlob_ptr(inputData, row, col);
            for (int ch = 0; ch < outputData->channels; ch++) {
                const float* pF = CDataBlob_ptr(&filters->weights, 0, ch);
                pOut[ch] = dotProduct(pIn, pF, inputData->channels);
                pOut[ch] += filters->biases.data[ch];
            }
        }
    }
    return 1;
}

int convolution_3x3depthwise(const CDataBlob* inputData, const Filters* filters, CDataBlob* outputData) {
    //set all elements in outputData to zeros
    CDataBlob_zero(outputData);
#if defined(_OPENMP)
#pragma omp parallel for
#endif
    for (int row = 0; row < outputData->rows; row++) {
        int srcy_start = row - 1;
        int srcy_end = srcy_start + 3;
        srcy_start = MAX(0, srcy_start);
        srcy_end = MIN(srcy_end, inputData->rows);

        for (int col = 0; col < outputData->cols; col++) {
            float* pOut = CDataBlob_ptr(outputData, row, col);
            int srcx_start = col - 1;
            int srcx_end = srcx_start + 3;
            srcx_start = MAX(0, srcx_start);
            srcx_end = MIN(srcx_end, inputData->cols);


            for (int r = srcy_start; r < srcy_end; r++)
                for (int c = srcx_start; c < srcx_end; c++) {
                    int filter_r = r - row + 1;
                    int filter_c = c - col + 1;
                    int filter_idx = filter_r * 3 + filter_c;
                    vecMulAdd(CDataBlob_ptr(inputData, r, c), CDataBlob_ptr(&filters->weights, 0, filter_idx), pOut,
                              filters->num_filters);
                }
            vecAdd(CDataBlob_ptr(&filters->biases, 0, 0), pOut, filters->num_filters);
        }
    }
    return 1;
}

int relu(CDataBlob* inputoutputData) {
    if (CDataBlob_is_empty(inputoutputData)) {
        fprintf(stderr, "%s: The input data is empty.\n", __FUNCTION__);
        return 0;
    }

    int len = inputoutputData->cols * inputoutputData->rows * inputoutputData->channelStep / sizeof(float);


#if defined(_ENABLE_AVX512)
    __m512 a, bzeros;
    bzeros = _mm512_setzero_ps(); //zeros
    for( int i = 0; i < len; i+=16)
    {
        a = _mm512_load_ps(inputoutputData->data + i);
        a = _mm512_max_ps(a, bzeros);
        _mm512_store_ps(inputoutputData->data + i, a);
    }
#elif defined(_ENABLE_AVX2)
    __m256 a, bzeros;
    bzeros = _mm256_setzero_ps(); //zeros
    for (int i = 0; i < len; i += 8) {
        a = _mm256_load_ps(inputoutputData->data + i);
        a = _mm256_max_ps(a, bzeros);
        _mm256_store_ps(inputoutputData->data + i, a);
    }
#else
    for( int i = 0; i < len; i++)
        inputoutputData->data[i] *= (inputoutputData->data[i] >0);
#endif

    return 1;
}

void IntersectBBox(const NormalizedBBox* bbox1, const NormalizedBBox* bbox2,
                   NormalizedBBox* intersect_bbox) {
    if (bbox2->xmin > bbox1->xmax || bbox2->xmax < bbox1->xmin ||
        bbox2->ymin > bbox1->ymax || bbox2->ymax < bbox1->ymin) {
        // Return [0, 0, 0, 0] if there is no intersection.
        intersect_bbox->xmin = 0;
        intersect_bbox->ymin = 0;
        intersect_bbox->xmax = 0;
        intersect_bbox->ymax = 0;
    }
    else {
        intersect_bbox->xmin = (MAX(bbox1->xmin, bbox2->xmin));
        intersect_bbox->ymin = (MAX(bbox1->ymin, bbox2->ymin));
        intersect_bbox->xmax = (MIN(bbox1->xmax, bbox2->xmax));
        intersect_bbox->ymax = (MIN(bbox1->ymax, bbox2->ymax));
    }
}

float JaccardOverlap(const NormalizedBBox* bbox1, const NormalizedBBox* bbox2) {
    NormalizedBBox intersect_bbox;
    IntersectBBox(bbox1, bbox2, &intersect_bbox);
    float intersect_width, intersect_height;
    intersect_width = intersect_bbox.xmax - intersect_bbox.xmin;
    intersect_height = intersect_bbox.ymax - intersect_bbox.ymin;

    if (intersect_width > 0 && intersect_height > 0) {
        float intersect_size = intersect_width * intersect_height;
        float bsize1 = (bbox1->xmax - bbox1->xmin) * (bbox1->ymax - bbox1->ymin);
        float bsize2 = (bbox2->xmax - bbox2->xmin) * (bbox2->ymax - bbox2->ymin);
        return intersect_size / (bsize1 + bsize2 - intersect_size);
    }
    else {
        return 0.f;
    }
}

CDataBlob upsampleX2(const CDataBlob* inputData) {
    if (CDataBlob_is_empty(inputData)) {
        fprintf(stderr, "%s: The input data is empty.\n", __FUNCTION__);
        exit(1);
    }

    CDataBlob outData;
    CDataBlob_create(&outData, inputData->rows * 2, inputData->cols * 2, inputData->channels);

    for (int r = 0; r < inputData->rows; r++) {
        for (int c = 0; c < inputData->cols; c++) {
            const float* pIn = CDataBlob_ptr(inputData, r, c);
            int outr = r * 2;
            int outc = c * 2;
            for (int ch = 0; ch < inputData->channels; ++ch) {
                CDataBlob_ptr(&outData, outr, outc)[ch] = pIn[ch];
                CDataBlob_ptr(&outData, outr, outc + 1)[ch] = pIn[ch];
                CDataBlob_ptr(&outData, outr + 1, outc)[ch] = pIn[ch];
                CDataBlob_ptr(&outData, outr + 1, outc + 1)[ch] = pIn[ch];
            }
        }
    }
    return outData;
}

CDataBlob elementAdd(const CDataBlob* inputData1, const CDataBlob* inputData2) {
    if (inputData1->rows != inputData2->rows || inputData1->cols != inputData2->cols
        || inputData1->channels != inputData2->channels) {
        fprintf(stderr, "%s: The two input datas must be in the same shape.\n", __FUNCTION__);
        exit(1);
    }
    CDataBlob outData;
    CDataBlob_create(&outData, inputData1->rows, inputData1->cols, inputData1->channels);
    for (int r = 0; r < inputData1->rows; r++) {
        for (int c = 0; c < inputData1->cols; c++) {
            const float* pIn1 = CDataBlob_ptr(inputData1, r, c);
            const float* pIn2 = CDataBlob_ptr(inputData2, r, c);
            float* pOut = CDataBlob_ptr(&outData, r, c);
            vecAdd2(pIn1, pIn2, pOut, inputData1->channels);
        }
    }
    return outData;
}

CDataBlob convolution(const CDataBlob* inputData, const Filters* filters, int do_relu) {
    if (CDataBlob_is_empty(inputData) || CDataBlob_is_empty(&filters->weights) ||
        CDataBlob_is_empty(&filters->biases)) {
        fprintf(stderr, "%s: The input data or filter data is empty\n", __FUNCTION__);
        exit(1);
    }
    if (inputData->channels != filters->channels) {
        fprintf(stderr, "%s: The input data dimension cannot meet filters: %d vs %d\n", __FUNCTION__,
                inputData->channels, filters->channels);
        exit(1);
    }
    CDataBlob outputData;
    CDataBlob_create(&outputData, inputData->rows, inputData->cols, filters->num_filters);
    if (filters->is_pointwise && !filters->is_depthwise)
        convolution_1x1pointwise(inputData, filters, &outputData);
    else if (!filters->is_pointwise && filters->is_depthwise)
        convolution_3x3depthwise(inputData, filters, &outputData);
    else {
        fprintf(stderr, "%s: Unsupported filter type.\n", __FUNCTION__);
        exit(1);
    }

    if (do_relu)
        relu(&outputData);

    return outputData;
}

CDataBlob convolutionDP(const CDataBlob* inputData, const Filters* filtersP, const Filters* filtersD, int do_relu) {
    CDataBlob tmp = convolution(inputData, filtersP, 0);
    CDataBlob out = convolution(&tmp, filtersD, do_relu);
    return out;
}

CDataBlob convolution4layerUnit(const CDataBlob* inputData,
                                const Filters* filtersP1, const Filters* filtersD1,
                                const Filters* filtersP2, const Filters* filtersD2, int do_relu) {
    CDataBlob tmp = convolutionDP(inputData, filtersP1, filtersD1, 1);
    CDataBlob out = convolutionDP(&tmp, filtersP2, filtersD2, do_relu);
    return out;
}

//only 2X2 S2 is supported
CDataBlob maxpooling2x2S2(const CDataBlob* inputData) {
    if (CDataBlob_is_empty(inputData)) {
        fprintf(stderr, "%s: The input data is empty.\n", __FUNCTION__);
        exit(1);
    }
    int outputR = (int)(ceil((inputData->rows - 3.0f) / 2)) + 1;
    int outputC = (int)(ceil((inputData->cols - 3.0f) / 2)) + 1;
    int outputCH = inputData->channels;

    if (outputR < 1 || outputC < 1) {
        fprintf(stderr, "%s: The size of the output is not correct. (%d, %d).\n", __FUNCTION__, outputR, outputC);
        exit(1);
    }

    CDataBlob outputData;
    CDataBlob_create(&outputData, outputR, outputC, outputCH);
    CDataBlob_zero(&outputData);

    for (int row = 0; row < outputData.rows; row++) {
        for (int col = 0; col < outputData.cols; col++) {
            size_t inputMatOffsetsInElement[4];
            int elementCount = 0;

            int rstart = row * 2;
            int cstart = col * 2;
            int rend = MIN(rstart + 2, inputData->rows);
            int cend = MIN(cstart + 2, inputData->cols);

            for (int fr = rstart; fr < rend; fr++) {
                for (int fc = cstart; fc < cend; fc++) {
                    inputMatOffsetsInElement[elementCount++] = ((size_t) fr * inputData->cols + fc)
                        * inputData->channelStep / sizeof(float);
                }
            }

            float* pOut = CDataBlob_ptr(&outputData, row, col);
            float* pIn = inputData->data;

#if defined(_ENABLE_NEON)
            for (int ch = 0; ch < outputData.channels; ch += 4)
            {
                float32x4_t tmp;
                float32x4_t maxVal = vld1q_f32(pIn + ch + inputMatOffsetsInElement[0]);
                for (int ec = 1; ec < elementCount; ec++)
                {
                    tmp = vld1q_f32(pIn + ch + inputMatOffsetsInElement[ec]);
                    maxVal = vmaxq_f32(maxVal, tmp);
                }
                vst1q_f32(pOut + ch, maxVal);
            }
#elif defined(_ENABLE_AVX512)
            for (int ch = 0; ch < outputData.channels; ch += 16)
            {
                __m512 tmp;
                __m512 maxVal = _mm512_load_ps((__m512 const*)(pIn + ch + inputMatOffsetsInElement[0]));
                for (int ec = 1; ec < elementCount; ec++)
                {
                    tmp = _mm512_load_ps((__m512 const*)(pIn + ch + inputMatOffsetsInElement[ec]));
                    maxVal = _mm512_max_ps(maxVal, tmp);
                }
                _mm512_store_ps((__m512*)(pOut + ch), maxVal);
            }
#elif defined(_ENABLE_AVX2)
            for (int ch = 0; ch < outputData.channels; ch += 8) {
                __m256 tmp;
                __m256 maxVal = _mm256_load_ps((float const*)(pIn + ch + inputMatOffsetsInElement[0]));
                for (int ec = 1; ec < elementCount; ec++) {
                    tmp = _mm256_load_ps((float const*)(pIn + ch + inputMatOffsetsInElement[ec]));
                    maxVal = _mm256_max_ps(maxVal, tmp);
                }
                _mm256_store_ps(pOut + ch, maxVal);
            }
#else
            for (int ch = 0; ch < outputData.channels; ch++)
            {
                float maxVal = pIn[ch + inputMatOffsetsInElement[0]];
                for (int ec = 1; ec < elementCount; ec++)
                {
                    maxVal = MAX(maxVal, pIn[ch + inputMatOffsetsInElement[ec]]);
                }
                pOut[ch] = maxVal;
            }
#endif
        }
    }
    return outputData;
}
