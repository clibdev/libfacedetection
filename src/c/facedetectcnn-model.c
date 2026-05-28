#include "facedetectcnn.h"

#define TIME_START
#define TIME_END(FUNCNAME)

#define NUM_CONV_LAYER 53

extern ConvInfoStruct param_pConvInfo[NUM_CONV_LAYER];
static Filters g_pFilters[NUM_CONV_LAYER];

static int param_initialized = 0;

static void init_parameters(void) {
    for (int i = 0; i < NUM_CONV_LAYER; i++)
        Filters_init(&g_pFilters[i], &param_pConvInfo[i]);
}

static int objectdetect_cnn(const unsigned char* rgbImageData, int width, int height, int step, FaceRect* faces, int max_faces) {
    TIME_START;
    if (!param_initialized) {
        init_parameters();
        param_initialized = 1;
    }
    TIME_END("init");

    TIME_START;
    CDataBlob fx = setDataFrom3x3S2P1to1x1S1P0FromImage(rgbImageData, width, height, 3, step, 32);
    TIME_END("convert data");

    /***************CONV0*********************/
    TIME_START;
    { CDataBlob tmp = convolution(&fx, &g_pFilters[0], 1); CDataBlob_free(&fx); fx = tmp; }
    TIME_END("conv_head");

    TIME_START;
    { CDataBlob tmp = convolutionDP(&fx, &g_pFilters[1], &g_pFilters[2], 1); CDataBlob_free(&fx); fx = tmp; }
    TIME_END("conv0");

    TIME_START;
    { CDataBlob tmp = maxpooling2x2S2(&fx); CDataBlob_free(&fx); fx = tmp; }
    TIME_END("pool0");

    /***************CONV1*********************/
    TIME_START;
    { CDataBlob tmp = convolution4layerUnit(&fx, &g_pFilters[3], &g_pFilters[4], &g_pFilters[5], &g_pFilters[6], 1); CDataBlob_free(&fx); fx = tmp; }
    TIME_END("conv1");

    /***************CONV2*********************/
    TIME_START;
    { CDataBlob tmp = convolution4layerUnit(&fx, &g_pFilters[7], &g_pFilters[8], &g_pFilters[9], &g_pFilters[10], 1); CDataBlob_free(&fx); fx = tmp; }
    TIME_END("conv2");

    /***************CONV3*********************/
    TIME_START;
    { CDataBlob tmp = maxpooling2x2S2(&fx); CDataBlob_free(&fx); fx = tmp; }
    TIME_END("pool3");

    TIME_START;
    CDataBlob fb1 = convolution4layerUnit(&fx, &g_pFilters[11], &g_pFilters[12], &g_pFilters[13], &g_pFilters[14], 1);
    TIME_END("conv3");

    /***************CONV4*********************/
    TIME_START;
    { CDataBlob tmp = maxpooling2x2S2(&fx); CDataBlob_free(&fx); fx = tmp; }
    TIME_END("pool4");

    TIME_START;
    CDataBlob fb2 = convolution4layerUnit(&fx, &g_pFilters[15], &g_pFilters[16], &g_pFilters[17], &g_pFilters[18], 1);
    TIME_END("conv4");

    /***************CONV5*********************/
    TIME_START;
    { CDataBlob tmp = maxpooling2x2S2(&fb2); CDataBlob_free(&fb2); fb2 = tmp; }
    TIME_END("pool5");

    TIME_START;
    CDataBlob fb3 = convolution4layerUnit(&fb2, &g_pFilters[19], &g_pFilters[20], &g_pFilters[21], &g_pFilters[22], 1);
    TIME_END("conv5");

    CDataBlob pred_reg[3], pred_cls[3], pred_kps[3], pred_obj[3];
    /***************branch5*********************/
    TIME_START;
    { CDataBlob tmp = convolutionDP(&fb3, &g_pFilters[27], &g_pFilters[28], 1); CDataBlob_free(&fb3); fb3 = tmp; }
    pred_cls[2] = convolutionDP(&fb3, &g_pFilters[33], &g_pFilters[34], 0);
    pred_reg[2] = convolutionDP(&fb3, &g_pFilters[39], &g_pFilters[40], 0);
    pred_kps[2] = convolutionDP(&fb3, &g_pFilters[51], &g_pFilters[52], 0);
    pred_obj[2] = convolutionDP(&fb3, &g_pFilters[45], &g_pFilters[46], 0);
    TIME_END("branch5");

    /*****************add5*********************/
    TIME_START;
    { CDataBlob up = upsampleX2(&fb3); CDataBlob_free(&fb3); fb2 = elementAdd(&up, &fb2); CDataBlob_free(&up); }
    TIME_END("add5");

    /*****************add6*********************/
    TIME_START;
    { CDataBlob tmp = convolutionDP(&fb2, &g_pFilters[25], &g_pFilters[26], 1); CDataBlob_free(&fb2); fb2 = tmp; }
    pred_cls[1] = convolutionDP(&fb2, &g_pFilters[31], &g_pFilters[32], 0);
    pred_reg[1] = convolutionDP(&fb2, &g_pFilters[37], &g_pFilters[38], 0);
    pred_kps[1] = convolutionDP(&fb2, &g_pFilters[49], &g_pFilters[50], 0);
    pred_obj[1] = convolutionDP(&fb2, &g_pFilters[43], &g_pFilters[44], 0);
    TIME_END("branch4");

    /*****************add4*********************/
    TIME_START;
    { CDataBlob up = upsampleX2(&fb2); CDataBlob_free(&fb2); fb1 = elementAdd(&up, &fb1); CDataBlob_free(&up); }
    TIME_END("add4");

    /***************branch3*********************/
    TIME_START;
    { CDataBlob tmp = convolutionDP(&fb1, &g_pFilters[23], &g_pFilters[24], 1); CDataBlob_free(&fb1); fb1 = tmp; }
    pred_cls[0] = convolutionDP(&fb1, &g_pFilters[29], &g_pFilters[30], 0);
    pred_reg[0] = convolutionDP(&fb1, &g_pFilters[35], &g_pFilters[36], 0);
    pred_kps[0] = convolutionDP(&fb1, &g_pFilters[47], &g_pFilters[48], 0);
    pred_obj[0] = convolutionDP(&fb1, &g_pFilters[41], &g_pFilters[42], 0);
    TIME_END("branch3");

    /***************PRIORBOX*********************/
    TIME_START;
    CDataBlob prior3 = meshgrid(fb1.cols, fb1.rows, 8, 0.0f);
    CDataBlob prior4 = meshgrid(fb2.cols, fb2.rows, 16, 0.0f);
    CDataBlob prior5 = meshgrid(fb3.cols, fb3.rows, 32, 0.0f);
    TIME_END("prior");
    /***************PRIORBOX*********************/

    TIME_START;
    bbox_decode(&pred_reg[0], &prior3, 8);
    bbox_decode(&pred_reg[1], &prior4, 16);
    bbox_decode(&pred_reg[2], &prior5, 32);

    kps_decode(&pred_kps[0], &prior3, 8);
    kps_decode(&pred_kps[1], &prior4, 16);
    kps_decode(&pred_kps[2], &prior5, 32);

    CDataBlob cls_vec0 = blob2vector(&pred_cls[0]);
    CDataBlob cls_vec1 = blob2vector(&pred_cls[1]);
    CDataBlob cls_vec2 = blob2vector(&pred_cls[2]);
    CDataBlob reg_vec0 = blob2vector(&pred_reg[0]);
    CDataBlob reg_vec1 = blob2vector(&pred_reg[1]);
    CDataBlob reg_vec2 = blob2vector(&pred_reg[2]);
    CDataBlob kps_vec0 = blob2vector(&pred_kps[0]);
    CDataBlob kps_vec1 = blob2vector(&pred_kps[1]);
    CDataBlob kps_vec2 = blob2vector(&pred_kps[2]);
    CDataBlob obj_vec0 = blob2vector(&pred_obj[0]);
    CDataBlob obj_vec1 = blob2vector(&pred_obj[1]);
    CDataBlob obj_vec2 = blob2vector(&pred_obj[2]);

    CDataBlob cls = concat3(&cls_vec0, &cls_vec1, &cls_vec2);
    CDataBlob reg = concat3(&reg_vec0, &reg_vec1, &reg_vec2);
    CDataBlob kps = concat3(&kps_vec0, &kps_vec1, &kps_vec2);
    CDataBlob obj = concat3(&obj_vec0, &obj_vec1, &obj_vec2);

    // free intermediates
    CDataBlob_free(&cls_vec0); CDataBlob_free(&cls_vec1); CDataBlob_free(&cls_vec2);
    CDataBlob_free(&reg_vec0); CDataBlob_free(&reg_vec1); CDataBlob_free(&reg_vec2);
    CDataBlob_free(&kps_vec0); CDataBlob_free(&kps_vec1); CDataBlob_free(&kps_vec2);
    CDataBlob_free(&obj_vec0); CDataBlob_free(&obj_vec1); CDataBlob_free(&obj_vec2);
    CDataBlob_free(&pred_cls[0]); CDataBlob_free(&pred_cls[1]); CDataBlob_free(&pred_cls[2]);
    CDataBlob_free(&pred_reg[0]); CDataBlob_free(&pred_reg[1]); CDataBlob_free(&pred_reg[2]);
    CDataBlob_free(&pred_kps[0]); CDataBlob_free(&pred_kps[1]); CDataBlob_free(&pred_kps[2]);
    CDataBlob_free(&pred_obj[0]); CDataBlob_free(&pred_obj[1]); CDataBlob_free(&pred_obj[2]);
    CDataBlob_free(&prior3); CDataBlob_free(&prior4); CDataBlob_free(&prior5);

    sigmoid(&cls);
    sigmoid(&obj);
    TIME_END("decode");

    TIME_START;
    int num_faces = detection_output(&cls, &reg, &kps, &obj, 0.45f, 0.2f, 1000, 512, faces, max_faces);
    TIME_END("detection output");

    // cleanup
    CDataBlob_free(&cls); CDataBlob_free(&reg); CDataBlob_free(&kps); CDataBlob_free(&obj);
    CDataBlob_free(&fb1); CDataBlob_free(&fb2); CDataBlob_free(&fb3);

    return num_faces;
}

int* facedetect_cnn(unsigned char* result_buffer, unsigned char* rgb_image_data, int width, int height, int step) {
    if (!result_buffer) {
        fprintf(stderr, "%s: null buffer memory.\n", __FUNCTION__);
        return NULL;
    }
    // cleanup
    result_buffer[0] = 0;
    result_buffer[1] = 0;
    result_buffer[2] = 0;
    result_buffer[3] = 0;

    FaceRect faces[1024];
    int num_faces = objectdetect_cnn(rgb_image_data, width, height, step, faces, 1024);
    num_faces = MIN(num_faces, 1024); // 1024 = 0x9000 / (16 * 2 + 4)

    int* pCount = (int*)result_buffer;
    pCount[0] = num_faces;

    for (int i = 0; i < num_faces; i++) {
        short* p = ((short*)(result_buffer + 4)) + 16 * (size_t) i;
        p[0] = (short)(faces[i].score * 100);
        p[1] = (short)faces[i].x;
        p[2] = (short)faces[i].y;
        p[3] = (short)faces[i].w;
        p[4] = (short)faces[i].h;
        for (int lmidx = 0; lmidx < 10; lmidx++) {
            p[5 + lmidx] = (short)faces[i].lm[lmidx];
        }
    }

    return pCount;
}
