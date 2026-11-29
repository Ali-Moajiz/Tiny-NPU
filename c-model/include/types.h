#ifndef TYPES_H
#define TYPES_H
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#define ARRAY_SIZE 4u
#define OPERAND_SLOTS 2u
#define SRAM_BYTES 0x100000u
#define SRAM_LINES (SRAM_BYTES / 16u)
#define WEIGHT_BASE 0x00000u
#define WEIGHT_END 0xC0000u
#define ACTIVATION_BASE 0xC0000u
#define ACTIVATION_END 0xE0000u
#define BIAS_BASE 0xE0000u
#define BIAS_END 0xF0000u
#define CONFIG_BASE 0xF0000u
#define CONFIG_END 0xF1000u
#define ENTRY_PC 0xF1000u
/* One registered activation stage and one registered scaling stage. */
#define POST_PIPELINE_STAGES 2u
/* lane[0] is the least significant word, independent of host endianness. */
typedef struct
{
    uint32_t lane[4];
} Line128;
typedef struct
{
    int32_t value[4][4];
} TileSums;
enum {
    OPERAND_X,
    OPERAND_W,
    OPERAND_B,
    OPERAND_CFG
};
typedef uint8_t OperandField;
enum {
    WRITE_STREAM,
    WRITE_RESULT
};
typedef uint8_t WriteSource;
/* Control wires grouped by consumer. Tile selection is shared by MAC/POST.
* ISA fields stay full width until validation; these are logical wire widths. */
typedef struct {
    bool read, consume, write;
    uint32_t read_address, write_address;
    uint16_t byte_enable;
    WriteSource write_source;
} MemCtl;
typedef struct {
    bool enable;
    uint32_t slot, field;
} LatchCtl;
typedef struct {
    uint32_t slot, neurons, batch;
} TileCtl;
typedef struct {
    bool enable, accumulate;
    uint32_t k, k_count;
} MacCtl;
typedef struct {
    bool enable, forward;
    uint32_t column, forward_slot;
} PostCtl;
typedef struct {
    bool pop, push;
} StreamCtl;
typedef struct {
    MemCtl mem;
    LatchCtl latch;
    TileCtl tile;
    MacCtl mac;
    PostCtl post;
    StreamCtl stream;
    uint32_t pc;
    /* ISA instruction address, also observed by host traces. */
} Control;
static inline int8_t unpack_i8(uint32_t word, uint32_t byte)
{
    int v = (int)((word >> (8 * byte)) & 255u);
    return (int8_t)(v < 128 ? v : v - 256);
}

static inline int32_t unpack_i32(uint32_t word)
{
    return word <= INT32_MAX ? (int32_t)word : -1 - (int32_t)(UINT32_MAX - word);
}

static inline int8_t line_byte(Line128 line, uint32_t byte)
{
    return unpack_i8(line.lane[byte / 4], byte % 4);
}

static inline void line_set_byte(Line128 *line, uint32_t byte, uint8_t value)
{
    uint32_t shift = 8 * (byte % 4);
    line->lane[byte / 4] = (line->lane[byte / 4] & ~(UINT32_C(255) << shift)) | ((uint32_t)value << shift);
}

/* ---- Aligned physical address check ---- */
static inline bool isa_address(uint32_t address, uint32_t start, uint32_t end)
{
    return !(address & 15u) && end <= SRAM_BYTES && end >= 16u &&
    address >= start && address <= end - 16u;
}

/* ---- System bus payloads ---- */
typedef struct
{
    Line128 tile;
    bool valid;
} TileSignal;
typedef struct
{
    Line128 tile;
    bool valid;
    uint32_t neurons, batch;
} ResultSignal;
typedef struct
{
    bool input_valid, output_ready;
} StreamStatus;
/* One column of four vectors; configuration is selected once at readout.
* Physical stage registers are declared in post.h; these are combinational. */
typedef struct {
    int32_t value[4];
    uint8_t lane_mask, column;
    bool valid;
    Line128 config;
} ColumnReadout;
/* ---- Integer rounding primitive ---- */
/* Datapath operation: signed magnitude, quotient/remainder, tie-to-even mux.
* Callers validate shift <= 62. No floating point or signed right shift. */
static inline int64_t pe_round_shift(int64_t value, uint32_t shift)
{
    if (!shift) return value;
    bool negative = value < 0;
    uint64_t magnitude = negative ? (uint64_t)(-(value + 1)) + 1 : (uint64_t)value;
    uint64_t divisor = UINT64_C(1) << shift;
    uint64_t quotient = magnitude >> shift;
    uint64_t remainder = magnitude & (divisor - 1);
    if (remainder > divisor / 2 || (remainder == divisor / 2 && (quotient & 1)))
    quotient++;
    return negative ? -(int64_t)quotient : (int64_t)quotient;
}

/* One physical request; no arbitration or implicit queue. Byte addresses. */
typedef struct {
    bool en, we;
    uint32_t address;
    Line128 data;
    uint16_t byte_enable;
} MemReq;
typedef struct {
    TileSignal memory, input;
    StreamStatus stream;
    uint32_t expected_batch;
} CoreInputs;
typedef struct {
    MemReq memory;
    bool read_consume, input_ready, output_valid, input_fire, output_fire;
    Line128 output_data;
} CoreOutputs;
enum {
    FAULT_NONE, FAULT_CONTROLLER, FAULT_OPERAND, FAULT_POST,
    FAULT_PE_READOUT, FAULT_FEEDBACK, FAULT_OVERFLOW,
    FAULT_ACTIVATION, FAULT_SCALE, FAULT_PACK, FAULT_MEMORY, FAULT_STREAM
};
typedef uint8_t FaultCode;
typedef struct {
    FaultCode code;
    uint32_t vector, neuron;
} Fault;
#endif
