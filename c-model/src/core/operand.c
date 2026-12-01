#include "operand.h"
#include "post.h"
OperandWires operand_select(const OperandRegisters *r, Control c)
{
    OperandWires w = {0};
    if (c.tile.slot >= OPERAND_SLOTS) return w;
    const OperandSlot *s = &r->slot[c.tile.slot];
    for (uint32_t i = 0; i<ARRAY_SIZE; i++) {
        if (c.mac.enable && c.mac.k<ARRAY_SIZE) {
            w.x[i] = line_byte(s->operand[OPERAND_X], 4*i+c.mac.k);
            w.weight[i] = line_byte(s->operand[OPERAND_W], 4*i+c.mac.k);
        }
        w.bias[i] = unpack_i32(s->operand[OPERAND_B].lane[i]);
    }
    return w;
}

Fault operand_check(const OperandRegisters *r, Control c, TileSignal memory, ResultSignal result)
{
    (void)r;
    if (c.latch.enable && (c.latch.slot >= OPERAND_SLOTS || c.latch.field>OPERAND_CFG || !memory.valid ||
        c.mac.enable || c.post.forward || c.post.enable || (c.latch.field == OPERAND_CFG &&
        !activation_config_valid(memory.tile))))
    return (Fault){.code = FAULT_OPERAND};
    if (c.post.forward && (c.post.forward_slot >= OPERAND_SLOTS || !result.valid ||
        result.neurons != c.tile.neurons || result.batch != c.tile.batch || c.mac.enable || c.post.enable))
    return (Fault){.code = FAULT_OPERAND};
    return (Fault){0};
}

OperandRegisters operand_next(const OperandRegisters *r, Control c, TileSignal memory, ResultSignal result)
{
    OperandRegisters n = *r;
    if (c.latch.enable) {
        n.slot[c.latch.slot].operand[c.latch.field] = memory.tile;
        n.slot[c.latch.slot].loaded[c.latch.field] = true;
    }
    if (c.post.forward) {
        n.slot[c.post.forward_slot].operand[OPERAND_X] = result.tile;
        n.slot[c.post.forward_slot].loaded[OPERAND_X] = true;
    }
    return n;
}
