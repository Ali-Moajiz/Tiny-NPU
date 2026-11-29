#include "controller.h"
/* ---- Instruction decode ---- */
Instruction instruction_decode(Line128 r)
{
    Instruction i;
    i.opcode = r.lane[3] >> 28;
    i.src = (r.lane[2] >> 28) | ((r.lane[3] & 0x0fffffffU) << 4);
    i.dest = (r.lane[1] >> 28) | ((r.lane[2] & 0x0fffffffU) << 4);
    i.dims = r.lane[1] & 0x0fffffffU;
    i.flags = r.lane[0];
    return i;
}

/* ---- Instruction-specific control and legality ---- */
static bool dimensions(Instruction i, bool mac)
{
    uint32_t n = instruction_n(i), v = instruction_v(i), k = instruction_k(i);
    return !(i.dims >> 12) && n >= 1 && n <= 4 && v >= 1 && v <= 4 && (mac ? (k >= 1 && k <= 4) : k == 0);
}

static bool validate_stream_load(Instruction i)
{
    return !i.src && !i.flags && i.dims == 16 && isa_address(i.dest, ACTIVATION_BASE, ACTIVATION_END);
}

static bool validate_stream_store(Instruction i)
{
    return !i.dest && !i.flags && i.dims == 16 && isa_address(i.src, ACTIVATION_BASE, ACTIVATION_END);
}

static bool validate_load_operand(Instruction i)
{
    static const uint32_t begin[] = {ACTIVATION_BASE, WEIGHT_BASE, BIAS_BASE, CONFIG_BASE},
    end[] = {ACTIVATION_END, WEIGHT_END, BIAS_END, CONFIG_END};
    return i.dest <= 7 && !i.flags && i.dims == 16 && isa_address(i.src, begin[i.dest & 3], end[i.dest & 3]);
}

static bool validate_mac(Instruction i)
{
    return dimensions(i, true) && !i.src && !i.dest && !(i.flags & ~3u);
}

static bool validate_post(Instruction i)
{
    return dimensions(i, false) && !i.src && !(i.flags & ~5u) &&
        ((i.flags & 4) ? isa_address(i.dest, ACTIVATION_BASE, ACTIVATION_END) : !i.dest);
}

static bool validate_forward(Instruction i)
{
    return dimensions(i, false) && !i.src && i.dest < 2 && !i.flags;
}

static bool validate_loop_start(Instruction i)
{
    return i.src && !i.dims && !i.flags && isa_address(i.dest, ENTRY_PC, SRAM_BYTES);
}

static bool validate_loop_end(Instruction i)
{
    return !i.src && !i.dims && !i.flags && isa_address(i.dest, ENTRY_PC, SRAM_BYTES);
}

static bool validate_halt(Instruction i)
{
    return !i.src && !i.dest && !i.dims && !i.flags;
}

static void tile_control(const ControllerRegisters *c, Control *out)
{
    Instruction i = c->instruction;
    out->tile.slot = i.flags & 1;
    out->tile.neurons = instruction_n(i);
    out->tile.batch = instruction_v(i);
}

static bool batch_matches(const CoreInputs *in, Control out)
{
    return !in->expected_batch || in->expected_batch == out.tile.batch;
}

static ExecStatus stream_load(const ControllerRegisters *c, const CoreInputs *in, Control *out)
{
    if (!in->stream.input_valid)
    return EXEC_WAIT;
    out->mem.write = true;
    out->mem.write_address = c->instruction.dest;
    out->mem.byte_enable = 0xffff;
    out->mem.write_source = WRITE_STREAM;
    out->stream.pop = true;
    return EXEC_DONE;
}

static ExecStatus load_operand(const ControllerRegisters *c, const CoreInputs *in, Control *out)
{
    Instruction i = c->instruction;
    if (!c->step)
    {
        out->mem.read = true;
        out->mem.read_address = i.src;
        return EXEC_PROGRESS;
    }
    if (!in->memory.valid)
    return EXEC_WAIT;
    out->mem.consume = true;
    out->latch.enable = true;
    out->latch.slot = i.dest >> 2;
    out->latch.field = i.dest & 3;
    return EXEC_DONE;
}

static ExecStatus exec_mac(const ControllerRegisters *c, const CoreInputs *in, Control *out)
{
    (void)in;
    tile_control(c, out);
    if (!batch_matches(in, *out))
    return EXEC_FAULT;
    out->mac.enable = true;
    out->mac.accumulate = (c->instruction.flags & 2) != 0;
    out->mac.k = c->step;
    out->mac.k_count = instruction_k(c->instruction);
    return out->mac.k + 1 == out->mac.k_count ? EXEC_DONE : EXEC_PROGRESS;
}

static ExecStatus post_proc(const ControllerRegisters *c, const CoreInputs *in, Control *out)
{
    (void)in;
    tile_control(c, out);
    if (!batch_matches(in, *out))
    return EXEC_FAULT;
    /* Read one neuron column per clock into the four activation lanes.
    * Drain activation + scaling before the packer's last capture. A store
    * sees that registered tile on the following clock. */
    out->post.enable = c->step < out->tile.neurons;
    out->post.column = c->step;
    uint32_t last_capture = out->tile.neurons + POST_PIPELINE_STAGES - 1;
    bool store = (c->instruction.flags & 4) != 0;
    if (c->step < last_capture + (uint32_t)store)
    return EXEC_PROGRESS;
    if (store)
    {
        out->mem.write = true;
        out->mem.write_address = c->instruction.dest;
        out->mem.byte_enable = 0xffff;
        out->mem.write_source = WRITE_RESULT;
    }
    return EXEC_DONE;
}

static ExecStatus forward(const ControllerRegisters *c, const CoreInputs *in, Control *out)
{
    (void)in;
    tile_control(c, out);
    if (!batch_matches(in, *out))
    return EXEC_FAULT;
    out->post.forward = true;
    out->post.forward_slot = c->instruction.dest;
    return EXEC_DONE;
}

static ExecStatus stream_store(const ControllerRegisters *c, const CoreInputs *in, Control *out)
{
    if (!c->step)
    {
        out->mem.read = true;
        out->mem.read_address = c->instruction.src;
        return EXEC_PROGRESS;
    }
    if (!in->memory.valid || !in->stream.output_ready)
    return EXEC_WAIT;
    out->mem.consume = true;
    out->stream.push = true;
    return EXEC_DONE;
}

static ExecStatus loop_start(const ControllerRegisters *c, const CoreInputs *in, Control *out)
{
    (void)in;
    (void)out;
    return c->loop_active || c->instruction.dest != c->pc + 16 ? EXEC_FAULT : EXEC_DONE;
}

static void retire_loop_start(ControllerRegisters *c)
{
    c->loop_active = true;
    c->loop_remaining = c->instruction.src;
    c->loop_pc = c->instruction.dest;
}

static ExecStatus loop_end(const ControllerRegisters *c, const CoreInputs *in, Control *out)
{
    (void)in;
    (void)out;
    return !c->loop_active || c->loop_pc != c->instruction.dest ? EXEC_FAULT : EXEC_DONE;
}

static void retire_loop_end(ControllerRegisters *c)
{
    if (--c->loop_remaining)
    c->next_pc = c->loop_pc;
    else
    c->loop_active = false;
}

static ExecStatus halt(const ControllerRegisters *c, const CoreInputs *in, Control *out)
{
    (void)in;
    (void)out;
    return c->loop_active ? EXEC_FAULT : EXEC_DONE;
}

static void retire_halt(ControllerRegisters *c) {
    c->done = true;
}

/* Fixed ISA dispatch. Helpers remain separate so each instruction is readable. */
static bool validate(Instruction i)
{
    switch (i.opcode) {
    case OP_STREAM_LOAD: return validate_stream_load(i);
    case OP_EXEC_MAC: return validate_mac(i);
    case OP_POST_PROC: return validate_post(i);
    case OP_FORWARD: return validate_forward(i);
    case OP_STREAM_STORE: return validate_stream_store(i);
    case OP_LOOP_START: return validate_loop_start(i);
    case OP_LOOP_END: return validate_loop_end(i);
    case OP_LOAD_OPERAND: return validate_load_operand(i);
    case OP_HALT: return validate_halt(i);
    default: return false;
    }
}

static ExecStatus execute(const ControllerRegisters *r, const CoreInputs *in, Control *out)
{
    switch (r->instruction.opcode) {
    case OP_STREAM_LOAD: return stream_load(r, in, out);
    case OP_EXEC_MAC: return exec_mac(r, in, out);
    case OP_POST_PROC: return post_proc(r, in, out);
    case OP_FORWARD: return forward(r, in, out);
    case OP_STREAM_STORE: return stream_store(r, in, out);
    case OP_LOOP_START: return loop_start(r, in, out);
    case OP_LOOP_END: return loop_end(r, in, out);
    case OP_LOAD_OPERAND: return load_operand(r, in, out);
    case OP_HALT: return halt(r, in, out);
    default: return EXEC_FAULT;
    }
}

void controller_init(ControllerRegisters *r)
{
    *r = (ControllerRegisters){0};
    r->pc = ENTRY_PC;
    r->state = CTRL_FETCH;
}

ControllerEval controller_eval(const ControllerRegisters *r, const CoreInputs *in)
{
    ControllerEval e = {0};
    e.control.pc = r->pc;
    e.execution = EXEC_PROGRESS;
    switch (r->state) {
    case CTRL_FETCH:
        if (!isa_address(r->pc, ENTRY_PC, SRAM_BYTES)) goto bad;
        e.control.mem.read = true;
        e.control.mem.read_address = r->pc;
        break;
    case CTRL_RESPONSE:
        if (in->memory.valid) e.control.mem.consume = true;
        else e.execution = EXEC_WAIT;
        break;
    case CTRL_DECODE:
        e.decoded = instruction_decode(r->ir);
        if (!validate(e.decoded)) goto bad;
        break;
    case CTRL_DISPATCH:
        e.execution = execute(r, in, &e.control);
        if (e.execution == EXEC_FAULT) goto bad;
        break;
    case CTRL_UPDATE: break;
    default: goto bad;
    }
    return e;
bad:
    e.fault.code = FAULT_CONTROLLER;
    return e;
}

ControllerRegisters controller_next(const ControllerRegisters *r, const ControllerEval *e)
{
    ControllerRegisters n = *r;
    n.cycles++;
    if (e->execution == EXEC_WAIT) {
        n.bus_stall_cycles++;
        return n;
    }
    switch (r->state) {
    case CTRL_FETCH: n.state = CTRL_RESPONSE;
        break;
    case CTRL_RESPONSE: n.state = CTRL_DECODE;
        break;
        /* IR captured by netlist */
    case CTRL_DECODE:
        n.instruction = e->decoded;
        n.next_pc = r->pc+16;
        n.step = 0;
        n.state = CTRL_DISPATCH;
        break;
    case CTRL_DISPATCH:
        if (e->execution == EXEC_DONE) n.state = CTRL_UPDATE;
        else n.step++;
        break;
    case CTRL_UPDATE:
        switch (r->instruction.opcode) {
        case OP_LOOP_START: retire_loop_start(&n);
            break;
        case OP_LOOP_END: retire_loop_end(&n);
            break;
        case OP_HALT: retire_halt(&n);
            break;
        default: break;
        }
        n.instructions++;
        n.pc = n.next_pc;
        n.state = CTRL_FETCH;
        break;
    }
    return n;
}
