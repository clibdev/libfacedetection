#ifndef FACEDETECTION_H
#define FACEDETECTION_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdio.h>
#include <string.h>

#if defined(_ENABLE_AVX512) || defined(_ENABLE_AVX2)
#include <immintrin.h>
#endif

#if defined(_ENABLE_NEON)
#include "arm_neon.h"
#define _MAX_UINT8_VALUE 127
#else
#define _MAX_UINT8_VALUE 255
#endif

#if defined(_ENABLE_AVX512)
#define _MALLOC_ALIGN 512
#elif defined(_ENABLE_AVX2)
#define _MALLOC_ALIGN 256
#else
#define _MALLOC_ALIGN 128
#endif

#if defined(_ENABLE_AVX512)&& defined(_ENABLE_NEON)
#error Cannot enable the two of AVX512 and NEON at the same time.
#endif
#if defined(_ENABLE_AVX2)&& defined(_ENABLE_NEON)
#error Cannot enable the two of AVX and NEON at the same time.
#endif
#if defined(_ENABLE_AVX512)&& defined(_ENABLE_AVX2)
#error Cannot enable the two of AVX512 and AVX2 at the same time.
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

void* myAlloc(size_t size);
void myFree_(void* ptr);
#define myFree(ptr) (myFree_(*(ptr)), *(ptr)=0);

#ifndef MIN
#define MIN(a,b)  ((a) > (b) ? (b) : (a))
#endif

#ifndef MAX
#define MAX(a,b)  ((a) < (b) ? (b) : (a))
#endif

typedef struct FaceRect_
{
    float score;
    int x;
    int y;
    int w;
    int h;
    int lm[10];
} FaceRect;

typedef struct ConvInfoStruct_
{
    int channels;
    int num_filters;
    int is_depthwise;
    int is_pointwise;
    int with_relu;
    float* pWeights;
    float* pBiases;
} ConvInfoStruct;

typedef struct CDataBlob_
{
    int rows;
    int cols;
    int channels;
    int channelStep;
    float* data;
} CDataBlob;

static void CDataBlob_null(CDataBlob* blob) {
    if (blob->data) {
        myFree(&blob->data);
    }
    blob->rows = 0;
    blob->cols = 0;
    blob->channels = 0;
    blob->channelStep = 0;
    blob->data = NULL;
}

static void CDataBlob_zero(CDataBlob* blob) {
    if (blob->data) {
        memset(blob->data, 0, blob->channelStep * blob->rows * blob->cols);
    }
}

static int CDataBlob_create(CDataBlob* blob, int r, int c, int ch) {
    CDataBlob_null(blob);

    blob->rows = r;
    blob->cols = c;
    blob->channels = ch;

    int remBytes = (sizeof(float) * blob->channels) % (_MALLOC_ALIGN / 8);
    if (remBytes == 0)
        blob->channelStep = blob->channels * sizeof(float);
    else
        blob->channelStep = (blob->channels * sizeof(float)) + (_MALLOC_ALIGN / 8) - remBytes;
    blob->data = (float*)myAlloc((size_t)blob->rows * blob->cols * blob->channelStep);

    if (blob->data == NULL) {
        fprintf(stderr, "Failed to alloc memory for uint8 data blob: %d*%d*%d\n", blob->rows, blob->cols,
                blob->channels);

        return 0;
    }

    return 1;
}

static void CDataBlob_empty_init(CDataBlob* blob) {
    blob->rows = 0;
    blob->cols = 0;
    blob->channels = 0;
    blob->channelStep = 0;
    blob->data = NULL;
}

static void CDataBlob_init(CDataBlob* blob, int r, int c, int ch) {
    CDataBlob_create(blob, r, c, ch);
    CDataBlob_zero(blob);
}

static void CDataBlob_free(CDataBlob* blob) {
    CDataBlob_null(blob);
}

static void CDataBlob_copy(CDataBlob* blob, CDataBlob* other) {
    blob->data = other->data;
    other->data = NULL;
    blob->rows = other->rows;
    blob->cols = other->cols;
    blob->channels = other->channels;
    blob->channelStep = other->channelStep;
}

static int CDataBlob_is_empty(const CDataBlob* blob) {
    return (blob->rows <= 0 || blob->cols <= 0 || blob->channels == 0 || blob->data == NULL);
}

static float* CDataBlob_ptr(const CDataBlob* blob, int r, int c) {
    if (r < 0 || r >= blob->rows || c < 0 || c >= blob->cols)
        return NULL;

    return blob->data + ((size_t)r * blob->cols + c) * blob->channelStep;
}

static float CDataBlob_element(CDataBlob* blob, int r, int c, int ch) {
    if (blob->data) {
        if (r >= 0 && r < blob->rows &&
            c >= 0 && c < blob->cols &&
            ch >= 0 && ch < blob->channels
        ) {
            const float* p = CDataBlob_ptr(blob, r, c);

            return (p[ch]);
        }
    }

    return (float)(0);
}

typedef struct Filters_
{
    int channels;
    int num_filters;
    int is_depthwise;
    int is_pointwise;
    int with_relu;
    CDataBlob weights;
    CDataBlob biases;
} Filters;

static void Filters_empty_init(Filters* filters) {
    filters->channels = 0;
    filters->num_filters = 0;
    filters->is_depthwise = 0;
    filters->is_pointwise = 0;
    filters->with_relu = 0;
}

static void Filters_init(Filters* filters, const ConvInfoStruct* convinfo) {
    filters->channels = convinfo->channels;
    filters->num_filters = convinfo->num_filters;
    filters->is_depthwise = convinfo->is_depthwise;
    filters->is_pointwise = convinfo->is_pointwise;
    filters->with_relu = convinfo->with_relu;

    //1x1 point wise
    if (!filters->is_depthwise && filters->is_pointwise) {
        CDataBlob_create(&filters->weights, 1, filters->num_filters, filters->channels);
    }
    //3x3 depth wise
    else if (filters->is_depthwise && !filters->is_pointwise) {
        CDataBlob_create(&filters->weights, 1, 9, filters->channels);
    }
    else {
        fprintf(stderr, "Unsupported filter type. Only 1x1 point-wise and 3x3 depth-wise are supported.\n");
        return;
    }

    CDataBlob_create(&filters->biases, 1, 1, filters->num_filters);

    for (int i = 0; i < filters->weights.cols; i++) {
        memcpy(CDataBlob_ptr(&filters->weights, 0, i), convinfo->pWeights + filters->channels * i, filters->channels * sizeof(float));
    }

    memcpy(CDataBlob_ptr(&filters->biases, 0, 0), convinfo->pBiases, sizeof(float) * filters->num_filters);
}

static int objectdetect_cnn(const unsigned char* rgbImageData, int width, int height, int step, FaceRect* faces, int max_faces);

CDataBlob setDataFrom3x3S2P1to1x1S1P0FromImage(const unsigned char* inputData, int imgWidth, int imgHeight, int imgChannels, int imgWidthStep, int padDivisor);

CDataBlob convolution(const CDataBlob* inputData, const Filters* filters, int do_relu);

CDataBlob convolutionDP(const CDataBlob* inputData, const Filters* filtersP, const Filters* filtersD, int do_relu);

CDataBlob convolution4layerUnit(const CDataBlob* inputData, const Filters* filtersP1, const Filters* filtersD1, const Filters* filtersP2, const Filters* filtersD2, int do_relu);

CDataBlob maxpooling2x2S2(const CDataBlob* inputData);

CDataBlob elementAdd(const CDataBlob* inputData1, const CDataBlob* inputData2);

CDataBlob upsampleX2(const CDataBlob* inputData);

CDataBlob meshgrid(int feature_width, int feature_height, int stride, float offset);

void bbox_decode(CDataBlob* bbox_pred, const CDataBlob* priors, int stride);

void kps_decode(CDataBlob* kps_pred, const CDataBlob* priors, int stride);

CDataBlob concat3(const CDataBlob* inputData1, const CDataBlob* inputData2, const CDataBlob* inputData3);

CDataBlob blob2vector(const CDataBlob* inputData);

void sigmoid(CDataBlob* inputData);

int detection_output(const CDataBlob* cls, const CDataBlob* reg, const CDataBlob* kps, const CDataBlob* obj, float overlap_threshold, float confidence_threshold, int top_k, int keep_top_k, FaceRect* faces, int max_faces);

#ifdef __cplusplus
}
#endif

#endif //FACEDETECTION_H
