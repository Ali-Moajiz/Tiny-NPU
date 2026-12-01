#ifndef MAC_H
#define MAC_H
#include "operand.h"
typedef struct {
    int32_t accumulator;
    bool valid;
} MacPeRegisters;
typedef struct {
    int8_t x, w;
    int16_t product;
    int32_t addend;
    int64_t wide_sum;
} MacPeDatapath;
typedef struct {
    MacPeRegisters cell[4][4];
    bool valid, complete;
    uint32_t neurons, batch, next_k, k_count, compute_slot, post_next;
    uint64_t useful_macs, compute_cycles;
} MacRegisters;
typedef struct {
    MacPeDatapath pe[4][4];
    bool enabled[4][4];
    ColumnReadout readout;
    Fault fault;
} MacEval;
MacPeDatapath mac_pe_datapath(int8_t, int8_t, int32_t, int32_t, bool);
MacEval mac_eval(const MacRegisters *, const OperandRegisters *, OperandWires, Control);
MacRegisters mac_next(const MacRegisters *, const MacEval *, Control);
#endif
