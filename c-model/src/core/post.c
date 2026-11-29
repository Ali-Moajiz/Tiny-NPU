#include "post.h"
static bool parameter_valid(uint32_t mode, uint32_t parameter)
{
    switch (mode) {
    case ACT_BYPASS: case ACT_RELU: return parameter == 0;
    case ACT_LEAKY_RELU: return parameter <= 31;
    case ACT_CLIPPED_RELU: return parameter > 0 && parameter <= INT32_MAX;
    default: return false;
    }
}

bool activation_config_valid(Line128 c)
{
    return c.lane[0] > 0 && c.lane[0] <= INT32_MAX && c.lane[1] <= 62
 && parameter_valid(c.lane[2], c.lane[3]);
}

bool activation_value(int32_t input, uint32_t mode, uint32_t parameter, int32_t *output)
{
    if (!output || !parameter_valid(mode, parameter)) return false;
    /* Hardware choices: pass-through, sign mux, rounded shift, comparators.
    * No libm, floating-point activation, or implied tanh/sigmoid support. */
    switch (mode) {
    case ACT_BYPASS: *output = input;
        break;
    case ACT_RELU: *output = input < 0 ? 0 : input;
        break;
    case ACT_LEAKY_RELU:
        *output = input < 0 ? (int32_t)pe_round_shift(input, parameter) : input;
        break;
    case ACT_CLIPPED_RELU:
        *output = input < 0 ? 0 : input > (int32_t)parameter ? (int32_t)parameter : input;
        break;
    default: return false;
    }
    return true;
}

static int8_t clamp_i8(int64_t value)
{
    return value > INT8_MAX ? INT8_MAX : value < INT8_MIN ? INT8_MIN : (int8_t)value;
}

int8_t scale_clamp_value(int32_t value, int32_t multiplier, uint32_t shift)
{
    return clamp_i8(pe_round_shift((int64_t)value * multiplier, shift));
}

static uint8_t active_mask(uint32_t batch) {
    return (uint8_t)((1u << batch)-1u);
}

PostEval post_eval(const PostRegisters *r, const ColumnReadout *input, Control c)
{
    PostEval e = {0};
    e.act_header = (StageHeader){input->lane_mask, input->column, input->valid};
    e.scale_header = r->act_header;
    bool starting = c.post.enable && !c.post.column;
    if (starting && (r->collecting || r->act_header.valid || r->scale_header.valid)) goto bad;
    if (input->valid && (!c.post.enable || input->column != c.post.column || input->column >= c.tile.neurons ||
        c.tile.batch<1 || c.tile.batch>4 || c.tile.neurons<1 || c.tile.neurons>4 ||
        input->lane_mask != active_mask(c.tile.batch))) goto bad;
    if (input->valid && !starting && (!r->collecting || c.tile.neurons != r->context.neurons ||
        c.tile.batch != r->context.batch)) goto bad;
    if (r->act_header.valid && (!r->collecting || r->context.batch<1 || r->context.batch>4 ||
        r->context.neurons<1 || r->context.neurons>4 ||
        r->act_header.lane_mask != active_mask(r->context.batch) ||
        r->act_header.column >= r->context.neurons)) goto bad;
    Line128 cfg = starting?input->config:r->context.config;
    if (input->valid && !starting) {
        for (uint32_t i = 0; i<4; i++) if (input->config.lane[i] != cfg.lane[i]) goto bad;
    }
    for (uint32_t v = 0; v<4; v++) {
        if (input->valid && (input->lane_mask&(1u << v))) {
            if (!activation_config_valid(cfg) ||
                !activation_value(input->value[v], cfg.lane[2], cfg.lane[3], &e.activation[v].value)) {
                e.fault = (Fault){.code = FAULT_ACTIVATION, .vector = v};
                return e;
            }
        }
        /* Scaling reads OLD activation registers and the held post context. */
        if (r->act_header.valid && (r->act_header.lane_mask&(1u << v))) {
            uint32_t m = r->context.config.lane[0], shift = r->context.config.lane[1];
            if (!m || m>INT32_MAX || shift>62) {
                e.fault = (Fault){.code = FAULT_SCALE, .vector = v};
                return e;
            }
            e.product[v] = (int64_t)r->activation[v].value*m;
            e.rounded[v] = pe_round_shift(e.product[v], shift);
            e.scale[v].value = clamp_i8(e.rounded[v]);
        }
    }
    e.capture = r->scale_header.valid;
    if (e.capture && (!r->collecting || r->context.batch<1 || r->context.batch>4 || r->context.neurons<1 ||
        r->context.neurons>4 || r->scale_header.lane_mask != active_mask(r->context.batch) ||
        r->scale_header.column != r->next_column || r->scale_header.column >= r->context.neurons)) goto bad;
    return e;
bad: e.fault.code = FAULT_PACK;
    return e;
}

PostRegisters post_next(const PostRegisters *r, const PostEval *e, const ColumnReadout *input, Control c)
{
    PostRegisters n = *r;
    for (uint32_t v = 0; v<4; v++) {
        n.activation[v] = e->activation[v];
        n.scale[v] = e->scale[v];
    }
    n.act_header = e->act_header;
    n.scale_header = e->scale_header;
    if (c.post.enable && !c.post.column) {
        n.result = (ResultSignal){.neurons = c.tile.neurons, .batch = c.tile.batch};
        n.collecting = true;
        n.next_column = 0;
        n.context = (PostContext){input->config, c.tile.neurons, c.tile.batch};
    }
    if (e->capture) {
        for (uint32_t v = 0; v<4; v++) if (r->scale_header.lane_mask&(1u << v))
        line_set_byte(&n.result.tile, 4*v+r->scale_header.column, (uint8_t)r->scale[v].value);
        n.next_column++;
        if (n.next_column == n.context.neurons) {
            n.collecting = false;
            n.result.valid = true;
        }
    }
    return n;
}
