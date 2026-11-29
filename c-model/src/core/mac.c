#include "mac.h"
#include "post.h"
MacPeDatapath mac_pe_datapath(int8_t x, int8_t w, int32_t bias, int32_t accumulator, bool seed_bias)
{
    MacPeDatapath d;
    d.x = x;
    d.w = w;
    d.product = (int16_t)((int)x * (int)w);
    d.addend = seed_bias ? bias : accumulator;
    d.wide_sum = (int64_t)d.addend + d.product;
    return d;
}

static Fault check(const MacRegisters *r, const OperandRegisters *op, Control c)
{
    if (c.post.enable) {
        if (c.tile.slot >= OPERAND_SLOTS || !c.tile.neurons || c.tile.neurons > ARRAY_SIZE || !c.tile.batch ||
            c.tile.batch > ARRAY_SIZE || c.mac.enable || !r->valid || !r->complete ||
            r->neurons != c.tile.neurons || r->batch != c.tile.batch || c.post.column >= c.tile.neurons ||
            c.post.column != r->post_next || !op->slot[c.tile.slot].loaded[OPERAND_CFG] ||
            !activation_config_valid(op->slot[c.tile.slot].operand[OPERAND_CFG])) {
            return (Fault){.code = FAULT_POST};
        }
        for (uint32_t v = 0; v < ARRAY_SIZE; v++) {
            if (v < c.tile.batch && !r->cell[v][c.post.column].valid) {
                return (Fault){.code = FAULT_PE_READOUT, .vector = v, .neuron = c.post.column};
            }
        }
    }
    if (!c.mac.enable) return (Fault){0};
    if (c.tile.slot >= OPERAND_SLOTS || !c.tile.neurons || c.tile.neurons > ARRAY_SIZE || !c.tile.batch ||
        c.tile.batch > ARRAY_SIZE || !c.mac.k_count || c.mac.k_count > ARRAY_SIZE || c.mac.k >= c.mac.k_count ||
        c.post.enable) goto fault;
    const OperandSlot *s = &op->slot[c.tile.slot];
    if (!s->loaded[OPERAND_X] || !s->loaded[OPERAND_W] || (!c.mac.accumulate && !s->loaded[OPERAND_B])) goto fault;
    if (c.mac.k == 0) {
        if (c.mac.accumulate && (!r->valid || !r->complete || r->neurons != c.tile.neurons ||
            r->batch != c.tile.batch)) goto fault;
    } else if (!r->valid || r->complete || r->next_k != c.mac.k || r->neurons != c.tile.neurons ||
        r->batch != c.tile.batch || r->compute_slot != c.tile.slot || r->k_count != c.mac.k_count) goto fault;
    return (Fault){0};
fault: return (Fault){.code = FAULT_OPERAND};
}

MacEval mac_eval(const MacRegisters *r, const OperandRegisters *op, OperandWires w, Control c)
{
    MacEval e = {0};
    e.fault = check(r, op, c);
    if (e.fault.code) return e;
    if (c.post.enable) {
        e.readout.valid = true;
        e.readout.column = (uint8_t)c.post.column;
        e.readout.lane_mask = (uint8_t)((1u << c.tile.batch)-1u);
        e.readout.config = op->slot[c.tile.slot].operand[OPERAND_CFG];
        for (uint32_t v = 0; v<4; v++) if (v<c.tile.batch)
        e.readout.value[v] = r->cell[v][c.post.column].accumulator;
    }
    for (uint32_t v = 0; v<ARRAY_SIZE; v++) {
        for (uint32_t n = 0; n<ARRAY_SIZE; n++) {
            bool en = c.mac.enable && v<c.tile.batch && n<c.tile.neurons;
            e.enabled[v][n] = en;
            if (!en) continue;
            e.pe[v][n] = mac_pe_datapath(w.x[v], w.weight[n], w.bias[n], r->cell[v][n].accumulator, c.mac.k == 0 &&
                !c.mac.accumulate);
            if ((c.mac.k != 0 || c.mac.accumulate) && !r->cell[v][n].valid)
            e.fault = (Fault){FAULT_FEEDBACK, v, n};
            else if (e.pe[v][n].wide_sum<INT32_MIN || e.pe[v][n].wide_sum>INT32_MAX)
            e.fault = (Fault){FAULT_OVERFLOW, v, n};
            if (e.fault.code) return e;
        }
    }
    return e;
}

MacRegisters mac_next(const MacRegisters *r, const MacEval *e, Control c)
{
    MacRegisters n = *r;
    for (uint32_t v = 0; v<ARRAY_SIZE; v++) for (uint32_t j = 0; j<ARRAY_SIZE; j++) {
        if (e->enabled[v][j]) n.cell[v][j] = (MacPeRegisters){(int32_t)e->pe[v][j].wide_sum, true};
        if (c.post.enable && c.post.column+1 == c.tile.neurons) n.cell[v][j].valid = false;
    }
    if (c.mac.enable) {
        n.valid = true;
        n.complete = c.mac.k+1 == c.mac.k_count;
        n.next_k = c.mac.k+1;
        n.k_count = c.mac.k_count;
        n.compute_slot = c.tile.slot;
        n.neurons = c.tile.neurons;
        n.batch = c.tile.batch;
        n.post_next = 0;
        n.compute_cycles++;
        n.useful_macs+=c.tile.neurons*c.tile.batch;
    }
    if (c.post.enable) {
        n.post_next++;
        if (c.post.column+1 == c.tile.neurons) {
            n.valid = false;
            n.complete = false;
            n.post_next = 0;
        }
    }
    return n;
}
