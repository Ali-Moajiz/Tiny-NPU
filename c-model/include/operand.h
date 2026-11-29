#ifndef OPERAND_H
#define OPERAND_H
#include "types.h"
typedef struct {
    Line128 operand[4];
    bool loaded[4];
} OperandSlot;
typedef struct {
    OperandSlot slot[OPERAND_SLOTS];
} OperandRegisters;
typedef struct {
    int8_t x[4], weight[4];
    int32_t bias[4];
} OperandWires;
OperandWires operand_select(const OperandRegisters *, Control);
Fault operand_check(const OperandRegisters *, Control, TileSignal, ResultSignal);
OperandRegisters operand_next(const OperandRegisters *, Control, TileSignal, ResultSignal);
#endif
