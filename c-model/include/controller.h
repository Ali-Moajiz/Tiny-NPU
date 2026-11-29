#ifndef CONTROLLER_H
#define CONTROLLER_H
#include "types.h"
/* ---- 128-bit ISA ---- */
enum {
    OP_STREAM_LOAD = 1,
    OP_EXEC_MAC = 2,
    OP_POST_PROC = 3,
    OP_FORWARD = 4,
    OP_STREAM_STORE = 5,
    OP_LOOP_START = 6,
    OP_LOOP_END = 7,
    OP_LOAD_OPERAND = 8,
    OP_HALT = 15
};
typedef uint8_t Opcode;
typedef struct
{
    uint32_t opcode;
    uint32_t src, dest, dims, flags;
} Instruction;
Instruction instruction_decode(Line128 raw);
static inline uint32_t instruction_n(Instruction i) {
    return i.dims & 15;
}

static inline uint32_t instruction_v(Instruction i) {
    return (i.dims >> 4) & 15;
}

static inline uint32_t instruction_k(Instruction i) {
    return (i.dims >> 8) & 15;
}

/* ---- Controller state and ports ---- */
enum {
    CTRL_FETCH,
    CTRL_RESPONSE,
    CTRL_DECODE,
    CTRL_DISPATCH,
    CTRL_UPDATE
};
typedef uint8_t ControllerState;
enum {
    EXEC_PROGRESS,
    EXEC_WAIT,
    EXEC_DONE,
    EXEC_FAULT
};
typedef uint8_t ExecStatus;
typedef struct
{
    uint32_t pc, next_pc;
    Line128 ir;
    Instruction instruction;
    ControllerState state;
    uint32_t step;
    bool done, loop_active;
    uint32_t loop_remaining, loop_pc;
    uint64_t cycles, instructions, bus_stall_cycles;
} ControllerRegisters;
/* Combinational control decision; no persistent pointers or callbacks. */
typedef struct {
    Control control;
    Instruction decoded;
    ExecStatus execution;
    Fault fault;
} ControllerEval;
void controller_init(ControllerRegisters *);
ControllerEval controller_eval(const ControllerRegisters *, const CoreInputs *);
ControllerRegisters controller_next(const ControllerRegisters *, const ControllerEval *);
#endif
