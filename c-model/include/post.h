#ifndef POST_H
#define POST_H
#include "types.h"
enum {
    ACT_BYPASS, ACT_RELU, ACT_LEAKY_RELU, ACT_CLIPPED_RELU
};
bool activation_config_valid(Line128);
bool activation_value(int32_t, uint32_t, uint32_t, int32_t *);
int8_t scale_clamp_value(int32_t, int32_t, uint32_t);
typedef struct {
    int32_t value;
} ActivationPeRegisters;
typedef struct {
    int8_t value;
} ScalePeRegisters;
typedef struct {
    uint8_t lane_mask, column;
    bool valid;
} StageHeader;
typedef struct {
    Line128 config;
    uint32_t neurons, batch;
} PostContext;
typedef struct {
    ActivationPeRegisters activation[4];
    ScalePeRegisters scale[4];
    StageHeader act_header, scale_header;
    PostContext context;
    ResultSignal result;
    bool collecting;
    uint32_t next_column;
} PostRegisters;
typedef struct {
    ActivationPeRegisters activation[4];
    ScalePeRegisters scale[4];
    StageHeader act_header, scale_header;
    int64_t product[4], rounded[4];
    bool capture;
    Fault fault;
} PostEval;
PostEval post_eval(const PostRegisters *, const ColumnReadout *, Control);
PostRegisters post_next(const PostRegisters *, const PostEval *, const ColumnReadout *, Control);
#endif
