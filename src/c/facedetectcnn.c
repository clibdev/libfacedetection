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

CDataBlob setDataFrom3x3S2P1to1x1S1P0FromImage(const unsigned char* inputData, int imgWidth, int imgHeight, int imgChannels, int imgWidthStep, int padDivisor) {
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

typedef struct ScoredBBox_ {
    float score;
    NormalizedBBox bbox;
} ScoredBBox;

static int SortScoreBBoxPairDescend(const void* pair1, const void* pair2) {
    const ScoredBBox* a = (const ScoredBBox*)pair1;
    const ScoredBBox* b = (const ScoredBBox*)pair2;
    return a->score > b->score ? -1 : (a->score < b->score ? 1 : 0);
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
    if (inputData1->rows != inputData2->rows || inputData1->cols != inputData2->cols || inputData1->channels != inputData2->channels) {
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
    if (CDataBlob_is_empty(inputData) || CDataBlob_is_empty(&filters->weights) || CDataBlob_is_empty(&filters->biases)) {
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

CDataBlob convolution4layerUnit(const CDataBlob* inputData, const Filters* filtersP1, const Filters* filtersD1, const Filters* filtersP2, const Filters* filtersD2, int do_relu) {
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
                    inputMatOffsetsInElement[elementCount++] = ((size_t) fr * inputData->cols + fc) * inputData->channelStep / sizeof(float);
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

CDataBlob meshgrid(int feature_width, int feature_height, int stride, float offset) {
    CDataBlob out;
    CDataBlob_init(&out, feature_height, feature_width, 2);
    for (int r = 0; r < feature_height; ++r) {
        float rx = (float)(r * stride) + offset;
        for (int c = 0; c < feature_width; ++c) {
            float* p = CDataBlob_ptr(&out, r, c);
            p[0] = (float)(c * stride) + offset;
            p[1] = rx;
        }
    }
    return out;
}

void bbox_decode(CDataBlob* bbox_pred, const CDataBlob* priors, int stride) {
    if (bbox_pred->cols != priors->cols || bbox_pred->rows != priors->rows) {
        fprintf(stderr, "%s: Mismatch between feature map and anchor size. (%d, %d) vs (%d, %d).\n",
                __FUNCTION__, bbox_pred->rows, bbox_pred->cols, priors->rows, priors->cols);
        exit(1);
    }
    if (bbox_pred->channels != 4) {
        fprintf(stderr, "%s: The bbox dim must be 4.\n", __FUNCTION__);
        exit(1);
    }
    float fstride = (float)stride;
    for (int r = 0; r < bbox_pred->rows; ++r) {
        for (int c = 0; c < bbox_pred->cols; ++c) {
            float* pb = CDataBlob_ptr(bbox_pred, r, c);
            const float* pp = CDataBlob_ptr(priors, r, c);
            float cx = pb[0] * fstride + pp[0];
            float cy = pb[1] * fstride + pp[1];
            float w = expf(pb[2]) * fstride;
            float h = expf(pb[3]) * fstride;
            pb[0] = cx - w / 2.f;
            pb[1] = cy - h / 2.f;
            pb[2] = cx + w / 2.f;
            pb[3] = cy + h / 2.f;
        }
    }
}

void kps_decode(CDataBlob* kps_pred, const CDataBlob* priors, int stride) {
    if (kps_pred->cols != priors->cols || kps_pred->rows != priors->rows) {
        fprintf(stderr, "%s: Mismatch between feature map and anchor size.\n", __FUNCTION__);
        exit(1);
    }
    if (kps_pred->channels & 1) {
        fprintf(stderr, "%s: The kps dim must be even.\n", __FUNCTION__);
        exit(1);
    }
    float fstride = (float)stride;
    int num_points = kps_pred->channels >> 1;

    for (int r = 0; r < kps_pred->rows; ++r) {
        for (int c = 0; c < kps_pred->cols; ++c) {
            float* pb = CDataBlob_ptr(kps_pred, r, c);
            const float* pp = CDataBlob_ptr(priors, r, c);
            for (int n = 0; n < num_points; ++n) {
                pb[2 * n] = pb[2 * n] * fstride + pp[0];
                pb[2 * n + 1] = pb[2 * n + 1] * fstride + pp[1];
            }
        }
    }
}

CDataBlob concat3(const CDataBlob* inputData1, const CDataBlob* inputData2, const CDataBlob* inputData3) {
    if (CDataBlob_is_empty(inputData1) || CDataBlob_is_empty(inputData2) || CDataBlob_is_empty(inputData3)) {
        fprintf(stderr, "%s: The input data is empty.\n", __FUNCTION__);
        exit(1);
    }

    if ((inputData1->cols != inputData2->cols) ||
        (inputData1->rows != inputData2->rows) ||
        (inputData1->cols != inputData3->cols) ||
        (inputData1->rows != inputData3->rows)) {
        fprintf(stderr, "%s: The three inputs must have the same size.\n", __FUNCTION__);
        exit(1);
    }
    int outputR = inputData1->rows;
    int outputC = inputData1->cols;
    int outputCH = inputData1->channels + inputData2->channels + inputData3->channels;

    if (outputR < 1 || outputC < 1 || outputCH < 1) {
        fprintf(stderr, "%s: The size of the output is not correct. (%d, %d, %d).\n",
                __FUNCTION__, outputR, outputC, outputCH);
        exit(1);
    }

    CDataBlob outputData;
    CDataBlob_create(&outputData, outputR, outputC, outputCH);

    for (int row = 0; row < outputData.rows; row++) {
        for (int col = 0; col < outputData.cols; col++) {
            float* pOut = CDataBlob_ptr(&outputData, row, col);
            const float* pIn1 = CDataBlob_ptr(inputData1, row, col);
            const float* pIn2 = CDataBlob_ptr(inputData2, row, col);
            const float* pIn3 = CDataBlob_ptr(inputData3, row, col);

            memcpy(pOut, pIn1, sizeof(float) * inputData1->channels);
            memcpy(pOut + inputData1->channels, pIn2, sizeof(float) * inputData2->channels);
            memcpy(pOut + inputData1->channels + inputData2->channels, pIn3, sizeof(float) * inputData3->channels);
        }
    }
    return outputData;
}

CDataBlob blob2vector(const CDataBlob* inputData) {
    if (CDataBlob_is_empty(inputData)) {
        fprintf(stderr, "%s: The input data is empty.\n", __FUNCTION__);
        exit(1);
    }

    CDataBlob outputData;
    CDataBlob_create(&outputData, 1, 1, inputData->cols * inputData->rows * inputData->channels);

    int bytesOfAChannel = inputData->channels * sizeof(float);
    float* pOut = CDataBlob_ptr(&outputData, 0, 0);
    for (int row = 0; row < inputData->rows; row++) {
        for (int col = 0; col < inputData->cols; col++) {
            const float* pIn = CDataBlob_ptr(inputData, row, col);
            memcpy(pOut, pIn, bytesOfAChannel);
            pOut += inputData->channels;
        }
    }

    return outputData;
}

void sigmoid(CDataBlob* inputData) {
    for (int r = 0; r < inputData->rows; ++r) {
        for (int c = 0; c < inputData->cols; ++c) {
            float* pIn = CDataBlob_ptr(inputData, r, c);
            for (int ch = 0; ch < inputData->channels; ++ch) {
                float v = pIn[ch];
                v = MIN(v, 88.3762626647949f);
                v = MAX(v, -88.3762626647949f);
                pIn[ch] = (float)(1.f / (1.f + expf(-v)));
            }
        }
    }
}

int detection_output(const CDataBlob* cls,
                     const CDataBlob* reg,
                     const CDataBlob* kps,
                     const CDataBlob* obj,
                     float overlap_threshold,
                     float confidence_threshold,
                     int top_k,
                     int keep_top_k,
                     FaceRect* faces,
                     int max_faces) {
    if (CDataBlob_is_empty(reg) || CDataBlob_is_empty(cls) || CDataBlob_is_empty(kps) || CDataBlob_is_empty(obj)) {
        fprintf(stderr, "%s: The input data is null.\n", __FUNCTION__);
        exit(1);
    }
    if (reg->cols != 1 || reg->rows != 1 || cls->cols != 1 || cls->rows != 1 ||
        kps->cols != 1 || kps->rows != 1 || obj->cols != 1 || obj->rows != 1) {
        fprintf(stderr, "%s: Only support vector format.\n", __FUNCTION__);
        exit(1);
    }

    if ((int)(kps->channels / obj->channels) != 10) {
        fprintf(stderr, "%s: Only support 5 keypoints. (%d)\n", __FUNCTION__, kps->channels);
        exit(1);
    }

    const float* pCls = CDataBlob_ptr(cls, 0, 0);
    const float* pReg = CDataBlob_ptr(reg, 0, 0);
    const float* pObj = CDataBlob_ptr(obj, 0, 0);
    const float* pKps = CDataBlob_ptr(kps, 0, 0);

    int total_anchors = cls->channels;
    int score_bbox_cap = total_anchors;
    ScoredBBox* score_bbox_vec = (ScoredBBox*) malloc(sizeof(ScoredBBox) * score_bbox_cap);

    // get the candidates those are > confidence_threshold
    int score_count = 0;
    for (int i = 0; i < total_anchors; ++i) {
        float conf = sqrtf(pCls[i] * pObj[i]);

        if (conf >= confidence_threshold) {
            if (score_count >= score_bbox_cap) {
                score_bbox_cap *= 2;
                score_bbox_vec = (ScoredBBox*) realloc(score_bbox_vec, sizeof(ScoredBBox) * score_bbox_cap);
            }
            NormalizedBBox bb;
            bb.xmin = pReg[4 * i];
            bb.ymin = pReg[4 * i + 1];
            bb.xmax = pReg[4 * i + 2];
            bb.ymax = pReg[4 * i + 3];

            // store the five landmarks
            memcpy(bb.lm, pKps + 10 * i, 10 * sizeof(float));
            score_bbox_vec[score_count].score = conf;
            score_bbox_vec[score_count].bbox = bb;
            score_count++;
        }
    }

    // Sort the score pair according to the scores in descending order
    qsort(score_bbox_vec, score_count, sizeof(ScoredBBox), SortScoreBBoxPairDescend);

    // Keep top_k scores if needed.
    if (top_k > -1 && top_k < score_count) {
        score_count = top_k;
    }

    // Do NMS
    int final_count = 0;
    ScoredBBox* final_score_bbox_vec = (ScoredBBox*)malloc(sizeof(ScoredBBox) * score_count);

    for (int i = 0; i < score_count; i++) {
        const NormalizedBBox bb1 = score_bbox_vec[i].bbox;
        int keep = 1;
        for (int k = 0; k < final_count; k++) {
            if (keep) {
                const NormalizedBBox bb2 = final_score_bbox_vec[k].bbox;
                float overlap = JaccardOverlap(&bb1, &bb2);
                keep = (overlap <= overlap_threshold);
            } else {
                break;
            }
        }
        if (keep) {
            final_score_bbox_vec[final_count++] = score_bbox_vec[i];
        }
    }

    if (keep_top_k > -1 && keep_top_k < final_count) {
        final_count = keep_top_k;
    }

    // copy the results to the output
    int num_faces = final_count;
    if (num_faces > max_faces) {
        num_faces = max_faces;
    }

    for (int fi = 0; fi < num_faces; fi++) {
        ScoredBBox pp = final_score_bbox_vec[fi];

        faces[fi].score = pp.score;
        faces[fi].x = (int)pp.bbox.xmin;
        faces[fi].y = (int)pp.bbox.ymin;
        faces[fi].w = (int)(pp.bbox.xmax - pp.bbox.xmin);
        faces[fi].h = (int)(pp.bbox.ymax - pp.bbox.ymin);
        // copy landmark data
        for (int i = 0; i < 10; ++i) {
            faces[fi].lm[i] = (int)pp.bbox.lm[i];
        }
    }

    free(score_bbox_vec);
    free(final_score_bbox_vec);

    return num_faces;
}
