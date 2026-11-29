#include "npu.h"
void core_init(Core *c)
{
    *c = (Core){0};
    controller_init(&c->controller);
}

/* Static netlist: every block reads old registers and explicit typed wires.
 * No state or external endpoint changes until the system accepts this edge.
 * Outputs are pre-edge requests, not outputs of the proposed next state. */
void core_eval(const Core *r, const CoreInputs *in, CoreEval *e)
{
    *e = (CoreEval){0};
    e->next = *r;
    if (r->fault.code || r->controller.done) {
        e->fault = r->fault;
        return;
    }
    e->wires.controller = controller_eval(&r->controller, in);
    Control c = e->wires.controller.control;
    e->fault = e->wires.controller.fault;
    if (e->fault.code) return;
    /* Physical write-data mux: data never passes through controller registers. */
    e->out.memory = (MemReq){
        .en = c.mem.read || c.mem.write,
        .we = c.mem.write,
        .address = c.mem.write ? c.mem.write_address : c.mem.read_address,
        .byte_enable = c.mem.byte_enable,
        .data = c.mem.write_source == WRITE_STREAM ? in->input.tile : r->post.result.tile
    };
    e->out.read_consume = c.mem.consume;
    e->out.input_fire = c.stream.pop;
    e->out.output_fire = c.stream.push;
    e->out.input_ready = r->controller.state == CTRL_DISPATCH &&
        r->controller.instruction.opcode == OP_STREAM_LOAD;
    e->out.output_valid = r->controller.state == CTRL_DISPATCH &&
        r->controller.instruction.opcode == OP_STREAM_STORE &&
        r->controller.step != 0 && in->memory.valid;
    e->out.output_data = in->memory.tile;
    /* A single request must not conceal two conflicting upstream intents. */
    bool bad_write = c.mem.write && (
        (c.mem.write_source == WRITE_STREAM && !in->input.valid) ||
        (c.mem.write_source == WRITE_RESULT && !r->post.result.valid) ||
        (c.mem.write_source != WRITE_STREAM && c.mem.write_source != WRITE_RESULT));
    if ((c.mem.read && c.mem.write) || bad_write) {
        e->fault.code = FAULT_MEMORY;
        return;
    }
    e->fault = operand_check(&r->operand, c, in->memory, r->post.result);
    if (e->fault.code) return;
    e->wires.operand = operand_select(&r->operand, c);
    e->wires.mac = mac_eval(&r->mac, &r->operand, e->wires.operand, c);
    e->fault = e->wires.mac.fault;
    if (e->fault.code) return;
    e->wires.post = post_eval(&r->post, &e->wires.mac.readout, c);
    e->fault = e->wires.post.fault;
    if (e->fault.code) return;
    /* D inputs: every block uses the same pre-edge state and settled wires. */
    e->next.controller = controller_next(&r->controller, &e->wires.controller);
    if (r->controller.state == CTRL_RESPONSE && in->memory.valid) e->next.controller.ir = in->memory.tile;
    e->next.operand = operand_next(&r->operand, c, in->memory, r->post.result);
    e->next.mac = mac_next(&r->mac, &e->wires.mac, c);
    e->next.post = post_next(&r->post, &e->wires.post, &e->wires.mac.readout, c);
}

/* Called only after external endpoint checks have also accepted this edge. */
void core_commit(Core *c, const CoreEval *e)
{
    if (e->fault.code) c->fault = e->fault;
    else *c = e->next;
}
