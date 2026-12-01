#ifndef NPU_H
#define NPU_H
#include "controller.h"
#include "mac.h"
#include "post.h"
/* All persistent core state. No pointers, memory images or host objects. */
typedef struct {
    ControllerRegisters controller;
    OperandRegisters operand;
    MacRegisters mac;
    PostRegisters post;
    Fault fault;
} Core;
typedef struct {
    ControllerEval controller;
    OperandWires operand;
    MacEval mac;
    PostEval post;
} CoreWires;
typedef struct {
    CoreWires wires;
    CoreOutputs out;
    Core next;
    Fault fault;
} CoreEval;
void core_init(Core *);
void core_eval(const Core *, const CoreInputs *, CoreEval *);
void core_commit(Core *, const CoreEval *);
#endif
