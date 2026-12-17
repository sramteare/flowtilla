/*
 * fake_nvml.c - the SH1 shadow's fake libnvidia-ml.so.1
 * (docs/cutover/shadow.md §1 "Fake hardware"; schema: tools/shadow/wrapper/README.md).
 *
 * A shared library that stands in for the NVIDIA management library so the
 * Python router (ctypes over serve/util/telemetry.py and serve/util/vram.py)
 * and Flowtilla (nvml-wrapper 0.13 / nvml-wrapper-sys 0.10, loaded by the name
 * "libnvidia-ml.so.1") both run over the fake-hardware state file instead of a
 * GPU. It is compiled at runtime by build.py into a scratch directory and
 * selected with LD_LIBRARY_PATH; no binary is committed.
 *
 * The state document (SHADOW_HW_STATE, one per router) is re-read and
 * re-parsed on every call - there is no cache of readings - so the driver's
 * edits are visible to the next call. The schema is the wrapper's:
 *
 *   {"v": 1,
 *    "cards":   [{"index": 0, "total_mib": 8192, "smi": 0, "token": "GPU-fake-...", "name": "..."}],
 *    "outside": [{"pid": 999, "cards": [0], "mib": 512}],
 *    "engines": [{"pid": 1234, "child_pid": 1235, "cards": [0], "mib": 4096}],
 *    ...}
 *
 * Free memory per card = total_mib - the outside and engines entries whose
 * "cards" name the card, by the one vocabulary (the card's smi number for an
 * int word, its token for a string word) - the same computation as
 * tools/shadow/wrapper/state.py::card_free_mib. The wire figures are unsigned,
 * so an over-committed card (held > total, where card_free_mib says negative)
 * reports free 0 and used = total; for every state that is not over-committed
 * the figures agree with card_free_mib exactly.
 *
 * ABI assumptions, taken from the crates the routers link (not guessed):
 *   - nvmlMemory_t / nvmlMemory_v2_t / nvmlProcessInfo_v1_t /
 *     nvmlProcessInfo_v2_t / nvmlPciInfo_t / nvmlUtilization_t layouts and the
 *     function signatures below match nvml-wrapper-sys 0.10.0's bindings.rs
 *     and the ctypes structures in basalt's telemetry.py / vram.py; the
 *     _Static_assert block pins the offsets this host's compiler produces.
 *   - nvmlDeviceGetMemoryInfo_v2 accepts exactly the version both routers
 *     send, NVML_STRUCT_VERSION(Memory, 2) = sizeof(nvmlMemory_v2_t) |
 *     (2 << 24) - 40 | (2 << 24) on this LP64 host (telemetry.py MemV2
 *     construction; nvml-wrapper device.rs memory_info) - both the major and
 *     the low size field; any other value, wrong size variant included, is
 *     NVML_ERROR_INVALID_ARGUMENT.
 *   - nvmlDeviceGetComputeRunningProcesses_v3 takes nvmlProcessInfo_t (the v2
 *     layout); the count query passes a NULL array and expects
 *     NVML_ERROR_INSUFFICIENT_SIZE with the needed count (nvml-wrapper's
 *     running_compute_processes_count), while Basalt passes a fixed 64-entry
 *     array (vram.py processes).
 *   - Device handles are opaque: the value (index + 1) cast to a pointer,
 *     never dereferenced, revalidated against the current state on every call.
 *   - gpuInstanceId / computeInstanceId are 0xFFFFFFFF ("not applicable"),
 *     the value nvml-wrapper filters to None and Basalt ignores.
 *   - nvmlSystemGetCudaDriverVersion and _v2 both take an int* (the
 *     nvml-wrapper-sys 0.10 bindings declare the same signature for both;
 *     telemetry.py calls each with byref(c)); both answer 12080, which both
 *     routers format "12.8".
 *   - nvmlDeviceGetUUID on a card whose state entry has no token (or an empty
 *     one) answers NVML_ERROR_NOT_SUPPORTED, so Flowtilla's kept-card identity
 *     falls back to the PCI bus id instead of binding an empty UUID.
 *
 * The JSON reader is strict where the schema is: numbers follow the JSON
 * grammar (no leading +, no leading zeros, every part carrying its digits;
 * strtoll/strtod overflow is refused), a NUL byte in the document is refused
 * rather than truncating at it, and a lone surrogate escape is refused. The
 * state fields that feed the figures are bounded at parse time - total_mib and
 * mib in [0, 2^40] (2^40 << 20 = 2^60 bytes, inside unsigned long long), pid
 * in [0, 2^32 - 1] (the wire field) - and the held-memory sum saturates instead
 * of overflowing, so no signed-overflow UB is reachable. Strings longer than
 * STR_MAX - 1 bytes are schema-invalid (refused, never truncated, so this
 * library and the fake nvidia-smi cannot diverge on them).
 *
 * Failure behaviour: a missing, unreadable or invalid state document fails the
 * call with NVML_ERROR_UNKNOWN and writes one terse line to stderr, once per
 * process - both routers read any non-zero return as "NVML unavailable" and
 * carry on without GPU figures. Calls before a successful nvmlInit* answer
 * NVML_ERROR_UNINITIALIZED, as the real library does.
 *
 * The non-memory readings (temperature, power, clocks, PCIe, utilization,
 * throttle reasons, driver and CUDA versions) are fixed, deterministic values,
 * the same for every card and every run, so both routers see one fake; the
 * driver does not script them in this slice.
 *
 * C11, standard library only; LP64 assumed (unsigned long long is 64-bit, as
 * on this host and in the crates' bindings).
 */

#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NVML_SUCCESS 0
#define NVML_ERROR_UNINITIALIZED 1
#define NVML_ERROR_INVALID_ARGUMENT 2
#define NVML_ERROR_NOT_SUPPORTED 3
#define NVML_ERROR_NOT_FOUND 6
#define NVML_ERROR_INSUFFICIENT_SIZE 7
#define NVML_ERROR_UNKNOWN 999

#define FAKE_DRIVER_VERSION "570.86.16"   /* below nvml-wrapper's 580 field-id threshold: the V12 scheme */
#define FAKE_CUDA_DRIVER_VERSION 12080    /* CUDA 12.8, as both routers format it ("12.8") */
#define FAKE_TEMP_C 33
#define FAKE_POWER_MW 42000
#define FAKE_POWER_LIMIT_MW 350000
#define FAKE_PCIE_GEN_CURR 1
#define FAKE_PCIE_GEN_MAX 4
#define FAKE_PCIE_WIDTH 16
#define FAKE_PCIE_KBPS 0
#define FAKE_CLOCK_SM_MHZ 1500
#define FAKE_CLOCK_MEM_MHZ 6000
#define FAKE_THROTTLE_BITS 0ULL
#define FAKE_INSTANCE_ID 0xFFFFFFFFu      /* NVML's "not applicable" for MIG instance ids */
#define STATE_MAX_BYTES (8u * 1024u * 1024u)
#define STR_MAX 256                       /* strings longer than STR_MAX - 1 bytes are schema-invalid */

/* the schema bounds of the fields that feed the figures: a MiB figure shifted
 * by 20 stays inside unsigned long long, a pid stays inside the wire's u32 */
#define SCHEMA_MIB_MAX (1LL << 40)
#define SCHEMA_PID_MAX 0xFFFFFFFFLL

/* the only nvmlMemory_v2_t version accepted: NVML_STRUCT_VERSION(Memory, 2),
 * sizeof(nvmlMemory_v2_t) | (2 << 24) - major and size field both */
#define NVML_MEMORY_V2_VERSION ((unsigned int)(sizeof(nvmlMemory_v2_t) | (2u << 24)))

typedef int nvmlReturn_t;
typedef struct nvmlDevice_st *nvmlDevice_t;

/* ---- the struct layouts the two routers' bindings agree on ---- */

typedef struct nvmlMemory_st {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
} nvmlMemory_t;

typedef struct nvmlMemory_v2_st {
    unsigned int version;
    unsigned long long total;
    unsigned long long reserved;
    unsigned long long free;
    unsigned long long used;
} nvmlMemory_v2_t;

typedef struct nvmlProcessInfo_v1_st {
    unsigned int pid;
    unsigned long long usedGpuMemory;
} nvmlProcessInfo_v1_t;

typedef struct nvmlProcessInfo_v2_st {
    unsigned int pid;
    unsigned long long usedGpuMemory;
    unsigned int gpuInstanceId;
    unsigned int computeInstanceId;
} nvmlProcessInfo_v2_t;

typedef struct nvmlPciInfo_st {
    char busIdLegacy[16];
    unsigned int domain;
    unsigned int bus;
    unsigned int device;
    unsigned int pciDeviceId;
    unsigned int pciSubSystemId;
    char busId[32];
} nvmlPciInfo_t;

typedef struct nvmlUtilization_st {
    unsigned int gpu;
    unsigned int memory;
} nvmlUtilization_t;

_Static_assert(offsetof(nvmlMemory_t, free) == 8 && offsetof(nvmlMemory_t, used) == 16
               && sizeof(nvmlMemory_t) == 24, "nvmlMemory_t layout");
_Static_assert(offsetof(nvmlMemory_v2_t, version) == 0
               && offsetof(nvmlMemory_v2_t, total) == 8
               && offsetof(nvmlMemory_v2_t, reserved) == 16
               && offsetof(nvmlMemory_v2_t, free) == 24
               && offsetof(nvmlMemory_v2_t, used) == 32
               && sizeof(nvmlMemory_v2_t) == 40, "nvmlMemory_v2_t layout");
_Static_assert(offsetof(nvmlProcessInfo_v1_t, pid) == 0
               && offsetof(nvmlProcessInfo_v1_t, usedGpuMemory) == 8
               && sizeof(nvmlProcessInfo_v1_t) == 16, "nvmlProcessInfo_v1_t layout");
_Static_assert(offsetof(nvmlProcessInfo_v2_t, pid) == 0
               && offsetof(nvmlProcessInfo_v2_t, usedGpuMemory) == 8
               && offsetof(nvmlProcessInfo_v2_t, gpuInstanceId) == 16
               && offsetof(nvmlProcessInfo_v2_t, computeInstanceId) == 20
               && sizeof(nvmlProcessInfo_v2_t) == 24, "nvmlProcessInfo_v2_t layout");
_Static_assert(offsetof(nvmlPciInfo_t, busIdLegacy) == 0
               && offsetof(nvmlPciInfo_t, domain) == 16
               && offsetof(nvmlPciInfo_t, bus) == 20
               && offsetof(nvmlPciInfo_t, device) == 24
               && offsetof(nvmlPciInfo_t, pciDeviceId) == 28
               && offsetof(nvmlPciInfo_t, pciSubSystemId) == 32
               && offsetof(nvmlPciInfo_t, busId) == 36
               && sizeof(nvmlPciInfo_t) == 68, "nvmlPciInfo_t layout");
_Static_assert(sizeof(nvmlUtilization_t) == 8, "nvmlUtilization_t layout");

/* ---- a small JSON reader for the state schema (no external library) ---- */

typedef enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } JKind;

typedef struct JValue JValue;
struct JValue {
    JKind kind;
    char *str;            /* J_STR: unescaped, NUL-terminated */
    long long num;        /* J_NUM: the integer value when is_int */
    int is_int;
    JValue **items;       /* J_ARR */
    int nitems;
    JValue **keys;        /* J_OBJ: keys are J_STR values */
    JValue **vals;
    int nkeys;
};

typedef struct {
    const char *p;
    const char *end;
    int depth;
} JParser;

static JValue *j_new(JKind kind)
{
    JValue *v = calloc(1, sizeof(JValue));
    if (v != NULL)
        v->kind = kind;
    return v;
}

static void j_free(JValue *v)
{
    int i;
    if (v == NULL)
        return;
    free(v->str);
    for (i = 0; i < v->nitems; i++)
        j_free(v->items[i]);
    free(v->items);
    for (i = 0; i < v->nkeys; i++) {
        j_free(v->keys[i]);
        j_free(v->vals[i]);
    }
    free(v->keys);
    free(v->vals);
    free(v);
}

static void j_skip_ws(JParser *j)
{
    while (j->p < j->end && (*j->p == ' ' || *j->p == '\t' || *j->p == '\n' || *j->p == '\r'))
        j->p++;
}

static int j_hex4(JParser *j, unsigned *out)
{
    unsigned val = 0;
    int i;
    if (j->end - j->p < 4)
        return 0;
    for (i = 0; i < 4; i++) {
        char c = j->p[i];
        unsigned d;
        if (c >= '0' && c <= '9')
            d = (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f')
            d = (unsigned)(c - 'a') + 10u;
        else if (c >= 'A' && c <= 'F')
            d = (unsigned)(c - 'A') + 10u;
        else
            return 0;
        val = val * 16u + d;
    }
    j->p += 4;
    *out = val;
    return 1;
}

/* one UTF-8 sequence for a code point, appended at *buf (growable) */
static int j_utf8(unsigned cp, char **buf, size_t *len, size_t *cap)
{
    char tmp[4];
    int n = 0;
    if (cp < 0x80u) {
        tmp[n++] = (char)cp;
    } else if (cp < 0x800u) {
        tmp[n++] = (char)(0xC0u | (cp >> 6));
        tmp[n++] = (char)(0x80u | (cp & 0x3Fu));
    } else if (cp < 0x10000u) {
        tmp[n++] = (char)(0xE0u | (cp >> 12));
        tmp[n++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        tmp[n++] = (char)(0x80u | (cp & 0x3Fu));
    } else {
        tmp[n++] = (char)(0xF0u | (cp >> 18));
        tmp[n++] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        tmp[n++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        tmp[n++] = (char)(0x80u | (cp & 0x3Fu));
    }
    if (*len + (size_t)n + 1 > *cap)
        return 0;
    memcpy(*buf + *len, tmp, (size_t)n);
    *len += (size_t)n;
    (*buf)[*len] = '\0';
    return 1;
}

static JValue *j_parse_string(JParser *j)
{
    size_t cap = 64, len = 0;
    char *buf = malloc(cap);
    JValue *v;
    if (buf == NULL)
        return NULL;
    buf[0] = '\0';
    j->p++; /* opening quote */
    for (;;) {
        unsigned cp;
        if (j->p >= j->end)
            goto fail;
        if (*j->p == '"') {
            j->p++;
            v = j_new(J_STR);
            if (v == NULL)
                goto fail;
            v->str = buf;
            return v;
        }
        if ((unsigned char)*j->p < 0x20u)
            goto fail;
        if (*j->p == '\\') {
            char esc;
            j->p++;
            if (j->p >= j->end)
                goto fail;
            esc = *j->p++;
            switch (esc) {
            case '"': case '\\': case '/': cp = (unsigned)esc; break;
            case 'b': cp = 8; break;
            case 'f': cp = 12; break;
            case 'n': cp = 10; break;
            case 'r': cp = 13; break;
            case 't': cp = 9; break;
            case 'u': {
                unsigned hi, lo;
                if (!j_hex4(j, &hi))
                    goto fail;
                if (hi >= 0xD800u && hi <= 0xDBFFu) {
                    /* a high surrogate: a complete pair is required, a lone one
                     * is refused rather than replaced */
                    if (j->end - j->p < 2 || j->p[0] != '\\' || j->p[1] != 'u')
                        goto fail;
                    j->p += 2;
                    if (!j_hex4(j, &lo) || lo < 0xDC00u || lo > 0xDFFFu)
                        goto fail;
                    cp = 0x10000u + ((hi - 0xD800u) << 10) + (lo - 0xDC00u);
                } else if (hi >= 0xDC00u && hi <= 0xDFFFu) {
                    goto fail;                /* a lone low surrogate */
                } else {
                    cp = hi;
                }
                break;
            }
            default:
                goto fail;
            }
            if (cp == 0u)
                goto fail;                  /* a decoded NUL (\0 escape): refused
                                             * here, never truncated into by the
                                             * strlen-based copy and length checks */
            if (len + 4 + 1 > cap) {
                char *bigger = realloc(buf, cap * 2);
                if (bigger == NULL)
                    goto fail;
                buf = bigger;
                cap *= 2;
            }
            if (!j_utf8(cp, &buf, &len, &cap))
                goto fail;
            continue;
        }
        if (len + 2 > cap) {
            char *bigger = realloc(buf, cap * 2);
            if (bigger == NULL)
                goto fail;
            buf = bigger;
            cap *= 2;
        }
        buf[len++] = *j->p++;
        buf[len] = '\0';
    }
fail:
    free(buf);
    return NULL;
}

static JValue *j_parse_number(JParser *j)
{
    const char *start = j->p;
    const char *q = j->p;
    int is_int = 1;
    JValue *v;

    /* the JSON grammar, strictly: an optional -, then 0 alone or a nonzero
     * digit run (no leading zeros), an optional fraction and exponent, each
     * carrying its digits - nothing may be fabricated from a partial match */
    if (q < j->end && *q == '-')
        q++;
    if (q >= j->end || *q < '0' || *q > '9')
        return NULL;
    if (*q == '0') {
        q++;
    } else {
        while (q < j->end && *q >= '0' && *q <= '9')
            q++;
    }
    if (q < j->end && *q == '.') {
        is_int = 0;
        q++;
        if (q >= j->end || *q < '0' || *q > '9')
            return NULL;
        while (q < j->end && *q >= '0' && *q <= '9')
            q++;
    }
    if (q < j->end && (*q == 'e' || *q == 'E')) {
        is_int = 0;
        q++;
        if (q < j->end && (*q == '-' || *q == '+'))
            q++;
        if (q >= j->end || *q < '0' || *q > '9')
            return NULL;
        while (q < j->end && *q >= '0' && *q <= '9')
            q++;
    }
    v = j_new(J_NUM);
    if (v == NULL)
        return NULL;
    v->is_int = is_int;
    {
        char tmp[32];
        size_t n = (size_t)(q - start);
        if (n >= sizeof(tmp)) {
            j_free(v);
            return NULL;                      /* absurdly long: refused, not truncated */
        }
        memcpy(tmp, start, n);
        tmp[n] = '\0';
        errno = 0;
        if (is_int) {
            v->num = strtoll(tmp, NULL, 10);
        } else {
            strtod(tmp, NULL);                /* the value is only read as an integer */
        }
        if (errno == ERANGE) {
            j_free(v);
            return NULL;
        }
    }
    j->p = q;
    return v;
}

static JValue *j_parse_value(JParser *j);

static JValue *j_parse_array(JParser *j)
{
    JValue *v = j_new(J_ARR);
    int cap = 8;
    if (v == NULL)
        return NULL;
    v->items = calloc((size_t)cap, sizeof(JValue *));
    if (v->items == NULL) {
        j_free(v);
        return NULL;
    }
    j->p++; /* [ */
    j_skip_ws(j);
    if (j->p < j->end && *j->p == ']') {
        j->p++;
        return v;
    }
    for (;;) {
        JValue *item;
        j_skip_ws(j);
        item = j_parse_value(j);
        if (item == NULL)
            goto fail;
        if (v->nitems == cap) {
            JValue **bigger;
            cap *= 2;
            bigger = realloc(v->items, (size_t)cap * sizeof(JValue *));
            if (bigger == NULL) {
                j_free(item);                 /* the parsed item is not in the array yet */
                goto fail;
            }
            v->items = bigger;
        }
        v->items[v->nitems++] = item;
        j_skip_ws(j);
        if (j->p >= j->end)
            goto fail;
        if (*j->p == ',') {
            j->p++;
            continue;
        }
        if (*j->p == ']') {
            j->p++;
            return v;
        }
        goto fail;
    }
fail:
    j_free(v);
    return NULL;
}

static JValue *j_parse_object(JParser *j)
{
    JValue *v = j_new(J_OBJ);
    int cap = 8;
    if (v == NULL)
        return NULL;
    v->keys = calloc((size_t)cap, sizeof(JValue *));
    v->vals = calloc((size_t)cap, sizeof(JValue *));
    if (v->keys == NULL || v->vals == NULL) {
        j_free(v);
        return NULL;
    }
    j->p++; /* { */
    j_skip_ws(j);
    if (j->p < j->end && *j->p == '}') {
        j->p++;
        return v;
    }
    for (;;) {
        JValue *key, *val;
        j_skip_ws(j);
        if (j->p >= j->end || *j->p != '"')
            goto fail;
        key = j_parse_string(j);
        if (key == NULL)
            goto fail;
        j_skip_ws(j);
        if (j->p >= j->end || *j->p != ':') {
            j_free(key);
            goto fail;
        }
        j->p++;
        j_skip_ws(j);
        val = j_parse_value(j);
        if (val == NULL) {
            j_free(key);
            goto fail;
        }
        if (v->nkeys == cap) {
            JValue **kb, **vb;
            cap *= 2;
            kb = realloc(v->keys, (size_t)cap * sizeof(JValue *));
            vb = realloc(v->vals, (size_t)cap * sizeof(JValue *));
            if (kb == NULL || vb == NULL) {
                if (kb != NULL)
                    v->keys = kb;
                if (vb != NULL)
                    v->vals = vb;
                j_free(key);
                j_free(val);
                goto fail;
            }
            v->keys = kb;
            v->vals = vb;
        }
        v->keys[v->nkeys] = key;
        v->vals[v->nkeys] = val;
        v->nkeys++;
        j_skip_ws(j);
        if (j->p >= j->end)
            goto fail;
        if (*j->p == ',') {
            j->p++;
            continue;
        }
        if (*j->p == '}') {
            j->p++;
            return v;
        }
        goto fail;
    }
fail:
    j_free(v);
    return NULL;
}

static JValue *j_parse_value(JParser *j)
{
    JValue *v = NULL;
    if (++j->depth > 128)
        return NULL;
    j_skip_ws(j);
    if (j->p >= j->end)
        goto done;
    switch (*j->p) {
    case '{':
        v = j_parse_object(j);
        break;
    case '[':
        v = j_parse_array(j);
        break;
    case '"':
        v = j_parse_string(j);
        break;
    case 't':
        if (j->end - j->p >= 4 && memcmp(j->p, "true", 4) == 0) {
            j->p += 4;
            v = j_new(J_BOOL);
            break;
        }
        v = NULL;
        break;
    case 'f':
        if (j->end - j->p >= 5 && memcmp(j->p, "false", 5) == 0) {
            j->p += 5;
            v = j_new(J_BOOL);
            break;
        }
        v = NULL;
        break;
    case 'n':
        if (j->end - j->p >= 4 && memcmp(j->p, "null", 4) == 0) {
            j->p += 4;
            v = j_new(J_NULL);
            break;
        }
        v = NULL;
        break;
    default:
        if (*j->p == '-' || *j->p == '+' || (*j->p >= '0' && *j->p <= '9'))
            v = j_parse_number(j);
        else
            v = NULL;
        break;
    }
done:
    j->depth--;
    return v;
}

static JValue *j_parse(const char *text)
{
    JParser j = {text, text + strlen(text), 0};
    JValue *v = j_parse_value(&j);
    if (v == NULL)
        return NULL;
    j_skip_ws(&j);
    if (j.p != j.end) {
        j_free(v);
        return NULL;
    }
    return v;
}

static JValue *j_obj_get(const JValue *obj, const char *key)
{
    int i;
    if (obj == NULL || obj->kind != J_OBJ)
        return NULL;
    for (i = 0; i < obj->nkeys; i++) {
        if (obj->keys[i]->kind == J_STR && strcmp(obj->keys[i]->str, key) == 0)
            return obj->vals[i];
    }
    return NULL;
}

/* ---- the state, extracted into plain C ---- */

/* one word of an entry's "cards" list: an int (an smi number) or a string (a token) */
typedef struct {
    int is_str;
    long long num;
    char str[STR_MAX];
} JWord;

typedef struct {
    long long total_mib;
    int smi_kind;                 /* 0 absent, 1 int, 2 string */
    long long smi_num;
    char smi_str[STR_MAX];
    char token[STR_MAX];
    int has_name;
    char name[STR_MAX];
} FCard;

typedef struct {
    long long pid;
    long long mib;
    JWord *cards;
    int ncards;
    int cap;
} FClaim;

typedef struct {
    FCard *cards;
    int ncards;
    FClaim *outside;
    int noutside;
    FClaim *engines;
    int nengines;
} FState;

static void fstate_free(FState *st)
{
    int i;
    if (st == NULL)
        return;
    free(st->cards);
    for (i = 0; i < st->noutside; i++)
        free(st->outside[i].cards);
    free(st->outside);
    for (i = 0; i < st->nengines; i++)
        free(st->engines[i].cards);
    free(st->engines);
    free(st);
}

/* copy into the fixed buffer; 0 when the source does not fit - the schema
 * refuses over-bound strings instead of truncating them, so this library and
 * the fake nvidia-smi cannot diverge on them */
static int copy_str(const char *src, char *dst, size_t cap)
{
    size_t n = strlen(src);
    if (n + 1 > cap)
        return 0;
    memcpy(dst, src, n + 1);
    return 1;
}

static int claim_add_word(FClaim *c, const JWord *w)
{
    if (c->ncards == c->cap) {
        JWord *bigger = realloc(c->cards, (size_t)(c->cap * 2 + 4) * sizeof(JWord));
        if (bigger == NULL)
            return 0;
        c->cards = bigger;
        c->cap = c->cap * 2 + 4;
    }
    c->cards[c->ncards++] = *w;
    return 1;
}

/* one entry of "outside" or "engines"; strict on types and bounds, the schema
 * is the wrapper's: pid and mib are non-negative integers within the wire's
 * range, the cards words are ints or strings that fit the buffers */
static int parse_claim(const JValue *obj, FClaim *out)
{
    const JValue *v;
    int i;
    memset(out, 0, sizeof(*out));
    v = j_obj_get(obj, "pid");
    if (v != NULL) {
        if (v->kind != J_NUM || !v->is_int || v->num < 0 || v->num > SCHEMA_PID_MAX)
            return 0;
        out->pid = v->num;
    }
    v = j_obj_get(obj, "mib");
    if (v != NULL) {
        if (v->kind != J_NUM || !v->is_int || v->num < 0 || v->num > SCHEMA_MIB_MAX)
            return 0;
        out->mib = v->num;
    }
    v = j_obj_get(obj, "cards");
    if (v == NULL)
        return 1;
    if (v->kind != J_ARR)
        return 0;
    for (i = 0; i < v->nitems; i++) {
        JWord w;
        memset(&w, 0, sizeof(w));
        if (v->items[i]->kind == J_NUM && v->items[i]->is_int) {
            w.num = v->items[i]->num;
        } else if (v->items[i]->kind == J_STR) {
            w.is_str = 1;
            if (!copy_str(v->items[i]->str, w.str, sizeof(w.str)))
                return 0;
        } else {
            return 0;
        }
        if (!claim_add_word(out, &w))
            return 0;
    }
    return 1;
}

static int parse_claims(const JValue *arr, FClaim **out, int *out_n)
{
    FClaim *claims;
    int i;
    *out = NULL;
    *out_n = 0;
    if (arr == NULL)
        return 1;
    if (arr->kind != J_ARR)
        return 0;
    claims = calloc((size_t)(arr->nitems > 0 ? arr->nitems : 1), sizeof(FClaim));
    if (claims == NULL)
        return 0;
    for (i = 0; i < arr->nitems; i++) {
        if (arr->items[i]->kind != J_OBJ || !parse_claim(arr->items[i], &claims[i])) {
            int k;
            for (k = 0; k <= i; k++)
                free(claims[k].cards);
            free(claims);
            return 0;
        }
    }
    *out = claims;
    *out_n = arr->nitems;
    return 1;
}

static int parse_cards(const JValue *arr, FCard **out, int *out_n)
{
    FCard *cards;
    int i;
    *out = NULL;
    *out_n = 0;
    if (arr == NULL)
        return 1;
    if (arr->kind != J_ARR)
        return 0;
    cards = calloc((size_t)(arr->nitems > 0 ? arr->nitems : 1), sizeof(FCard));
    if (cards == NULL)
        return 0;
    for (i = 0; i < arr->nitems; i++) {
        const JValue *v;
        if (arr->items[i]->kind != J_OBJ)
            goto bad;
        v = j_obj_get(arr->items[i], "total_mib");
        if (v != NULL) {
            if (v->kind != J_NUM || !v->is_int || v->num < 0 || v->num > SCHEMA_MIB_MAX)
                goto bad;
            cards[i].total_mib = v->num;
        }
        v = j_obj_get(arr->items[i], "smi");
        if (v != NULL) {
            if (v->kind == J_NUM && v->is_int) {
                cards[i].smi_kind = 1;
                cards[i].smi_num = v->num;
            } else if (v->kind == J_STR) {
                cards[i].smi_kind = 2;
                if (!copy_str(v->str, cards[i].smi_str, sizeof(cards[i].smi_str)))
                    goto bad;
            } else {
                goto bad;
            }
        }
        v = j_obj_get(arr->items[i], "token");
        if (v != NULL) {
            if (v->kind != J_STR)
                goto bad;
            if (!copy_str(v->str, cards[i].token, sizeof(cards[i].token)))
                goto bad;
        }
        v = j_obj_get(arr->items[i], "name");
        if (v != NULL) {
            if (v->kind != J_STR)
                goto bad;
            if (!copy_str(v->str, cards[i].name, sizeof(cards[i].name)))
                goto bad;
            cards[i].has_name = 1;
        }
        continue;
    bad:
        free(cards);
        return 0;
    }
    *out = cards;
    *out_n = arr->nitems;
    return 1;
}

/* ---- the one terse stderr line, once per process ---- */

/* the once-per-process state, safe under concurrent callers (the Python
 * telemetry sampler runs on a background thread): C11 atomics, so the init
 * gate and the warned flag have no data races */
static atomic_int g_warned = 0;
static atomic_int g_initialized = 0; /* set by a successful nvmlInit*, cleared by nvmlShutdown */

/* every read answers NVML_ERROR_UNINITIALIZED before a successful nvmlInit*,
 * as the real library does; the routers read that as "NVML unavailable" */
#define REQUIRE_INIT() \
    do { if (atomic_load(&g_initialized) == 0) return NVML_ERROR_UNINITIALIZED; } while (0)

static int state_fail(const char *fmt, ...)
{
    if (atomic_exchange(&g_warned, 1) == 0) {   /* the first failure speaks; the rest stay quiet */
        va_list ap;
        fprintf(stderr, "fake-nvml: ");
        va_start(ap, fmt);
        vfprintf(stderr, fmt, ap);
        va_end(ap);
        fputc('\n', stderr);
    }
    return NVML_ERROR_UNKNOWN;
}

static char *read_state_file(const char *path, size_t *len_out)
{
    FILE *f = fopen(path, "rb");
    char *buf;
    long size;
    size_t got;
    if (f == NULL)
        return NULL;
    if (fseek(f, 0, SEEK_END) != 0 || (size = ftell(f)) < 0 || (size_t)size > STATE_MAX_BYTES) {
        fclose(f);
        return NULL;
    }
    rewind(f);
    buf = malloc((size_t)size + 1);
    if (buf == NULL) {
        fclose(f);
        return NULL;
    }
    got = fread(buf, 1, (size_t)size, f);
    fclose(f);
    buf[got] = '\0';
    *len_out = got;
    return buf;
}

/*
 * The state document, parsed fresh. Returns 0 with *out set, or
 * NVML_ERROR_UNKNOWN (having written the one stderr line) when
 * SHADOW_HW_STATE is unset, the file is missing or unreadable, or the document
 * is not a JSON object or does not fit the schema. "cards", "outside" and
 * "engines" may be absent (empty); every other key is ignored.
 */
static int load_state(FState **out)
{
    const char *path = getenv("SHADOW_HW_STATE");
    FState *st;
    JValue *root;
    char *text;
    size_t len;

    *out = NULL;
    if (path == NULL || *path == '\0')
        return state_fail("SHADOW_HW_STATE is not set");
    text = read_state_file(path, &len);
    if (text == NULL)
        return state_fail("cannot read the state file at %s", path);
    if (memchr(text, '\0', len) != NULL) {
        /* a NUL byte would end every C string early and let the rest of the
         * document be read as something else: refuse it */
        free(text);
        return state_fail("%s contains a NUL byte", path);
    }
    root = j_parse(text);
    free(text);
    if (root == NULL || root->kind != J_OBJ) {
        j_free(root);
        return state_fail("%s is not a valid fake-hardware state JSON object", path);
    }
    st = calloc(1, sizeof(FState));
    if (st == NULL) {
        j_free(root);
        return state_fail("out of memory reading %s", path);
    }
    if (!parse_cards(j_obj_get(root, "cards"), &st->cards, &st->ncards)
        || !parse_claims(j_obj_get(root, "outside"), &st->outside, &st->noutside)
        || !parse_claims(j_obj_get(root, "engines"), &st->engines, &st->nengines)) {
        fstate_free(st);
        j_free(root);
        return state_fail("%s does not fit the fake-hardware state schema", path);
    }
    j_free(root);
    *out = st;
    return 0;
}

/* ---- the card vocabulary and the memory math ---- */

/*
 * Does the word name the card? The one vocabulary (wrapper README): an int
 * word is the card's smi number, a string word the smi (when a string) or the
 * token - exact membership, as state.py's find_card and card_free_mib do it.
 */
static int word_names_card(const JWord *w, const FCard *c)
{
    if (w->is_str) {
        if (c->smi_kind == 2 && strcmp(c->smi_str, w->str) == 0)
            return 1;
        return strcmp(c->token, w->str) == 0;
    }
    return c->smi_kind == 1 && c->smi_num == w->num;
}

static int claim_names_card(const FClaim *cl, const FCard *c)
{
    int i;
    for (i = 0; i < cl->ncards; i++) {
        if (word_names_card(&cl->cards[i], c))
            return 1;
    }
    return 0;
}

/* total - outside - engines, in MiB; may be negative, as card_free_mib may.
 * The mib figures are validated non-negative and <= SCHEMA_MIB_MAX at parse
 * time, and the sum saturates instead of overflowing, so no signed-overflow UB
 * is reachable however many claims the state carries. */
static long long add_mib(long long held, long long mib)
{
    if (mib > LLONG_MAX - held)
        return LLONG_MAX;
    return held + mib;
}

static long long card_held_mib(const FState *st, int idx)
{
    const FCard *c = &st->cards[idx];
    long long held = 0;
    int i;
    for (i = 0; i < st->noutside; i++) {
        if (claim_names_card(&st->outside[i], c))
            held = add_mib(held, st->outside[i].mib);
    }
    for (i = 0; i < st->nengines; i++) {
        if (claim_names_card(&st->engines[i], c))
            held = add_mib(held, st->engines[i].mib);
    }
    return held;
}

static unsigned long long mib_to_bytes(long long mib)
{
    return (unsigned long long)mib << 20;
}

/* the wire figures: free clamped at 0 (the fields are unsigned; an
 * over-committed card answers free 0, used = total, where card_free_mib says
 * negative), used = total - free, never negative */
static void card_memory(const FState *st, int idx,
                        unsigned long long *total, unsigned long long *free_b,
                        unsigned long long *used_b)
{
    long long held = card_held_mib(st, idx);
    long long free_mib = st->cards[idx].total_mib - held;
    *total = mib_to_bytes(st->cards[idx].total_mib);
    *free_b = free_mib < 0 ? 0ULL : mib_to_bytes(free_mib);
    *used_b = *total - *free_b;
}

/* the card's name: the state's "name" when it has one, else a deterministic fake */
static void card_name(const FState *st, int idx, char *buf, size_t cap)
{
    const FCard *c = &st->cards[idx];
    if (c->has_name && c->name[0] != '\0')
        copy_str(c->name, buf, cap);
    else
        snprintf(buf, cap, "Fake GPU %d", idx);
}

/* deterministic, injective PCI identity per card position: CUDA orders cards by
 * PCI bus id (CUDA_DEVICE_ORDER=PCI_BUS_ID), and the ranking must be stable */
static void fill_pci(int idx, nvmlPciInfo_t *pci)
{
    unsigned domain = 0;
    unsigned bus = (unsigned)(0x10 + idx);
    unsigned device = 0;
    memset(pci, 0, sizeof(*pci));
    pci->domain = domain;
    pci->bus = bus;
    pci->device = device;
    pci->pciDeviceId = 0x1000u + (unsigned)idx;
    pci->pciSubSystemId = 0x2000u + (unsigned)idx;
    snprintf(pci->busIdLegacy, sizeof(pci->busIdLegacy), "%04X:%02X:%02X.0", domain, bus, device);
    snprintf(pci->busId, sizeof(pci->busId), "%08X:%02X:%02X.0", domain, bus, device);
}

/* ---- handles: opaque (index + 1) as a pointer value, never dereferenced ---- */

static nvmlDevice_t handle_of(int idx)
{
    return (nvmlDevice_t)(uintptr_t)((unsigned)idx + 1u);
}

static int handle_index(nvmlDevice_t dev, const FState *st, unsigned *idx_out)
{
    uintptr_t raw = (uintptr_t)dev;
    if (dev == NULL || raw == 0)
        return NVML_ERROR_INVALID_ARGUMENT;
    if (raw - 1u >= (uintptr_t)st->ncards)
        return NVML_ERROR_INVALID_ARGUMENT;
    *idx_out = (unsigned)(raw - 1u);
    return NVML_SUCCESS;
}

/* load the state and validate the handle in one step; *st is owned by the
 * caller and must be freed with fstate_free on every path */
static int open_device(nvmlDevice_t device, FState **st_out, unsigned *idx_out)
{
    int rc = load_state(st_out);
    if (rc != NVML_SUCCESS)
        return rc;
    rc = handle_index(device, *st_out, idx_out);
    if (rc != NVML_SUCCESS)
        fstate_free(*st_out);
    return rc;
}

/* ---- the process list of a card ---- */

typedef struct {
    unsigned pid;
    unsigned long long used;
} FProc;

/* outside entries first, then engines, each in file order; the pid is the
 * entry's pid (the wrapper's for engines - the pid the router matches); the
 * used bytes are mib << 20 */
static int card_processes(const FState *st, int idx, FProc **out, int *out_n)
{
    const FCard *c = &st->cards[idx];
    int total = st->noutside + st->nengines;
    FProc *procs;
    int n = 0, i;
    *out = NULL;
    *out_n = 0;
    if (total == 0)
        return NVML_SUCCESS;
    procs = calloc((size_t)total, sizeof(FProc));
    if (procs == NULL)
        return NVML_ERROR_UNKNOWN;
    for (i = 0; i < st->noutside; i++) {
        if (claim_names_card(&st->outside[i], c)) {
            procs[n].pid = (unsigned)st->outside[i].pid;
            procs[n].used = mib_to_bytes(st->outside[i].mib);
            n++;
        }
    }
    for (i = 0; i < st->nengines; i++) {
        if (claim_names_card(&st->engines[i], c)) {
            procs[n].pid = (unsigned)st->engines[i].pid;
            procs[n].used = mib_to_bytes(st->engines[i].mib);
            n++;
        }
    }
    *out = procs;
    *out_n = n;
    return NVML_SUCCESS;
}

/*
 * The shared body of the three compute-process calls. infos NULL is the count
 * query (nvml-wrapper's running_compute_processes_count): the needed count is
 * written back and INSUFFICIENT_SIZE returned when there is at least one
 * process, SUCCESS when there are none. With a buffer: too small leaves it
 * untouched and answers INSUFFICIENT_SIZE with the needed count (nvml.h's
 * contract); large enough fills every entry and sets *count to what was
 * written. struct_v2 picks the v2/v3 layout (24-byte entries) over the v1
 * (16-byte).
 */
static int fill_processes(const FState *st, unsigned idx, void *infos,
                          unsigned *count, int struct_v2)
{
    FProc *procs = NULL;
    int n = 0, i, rc;
    rc = card_processes(st, (int)idx, &procs, &n);
    if (rc != NVML_SUCCESS)
        return rc;
    if (infos == NULL) {
        *count = (unsigned)n;
        free(procs);
        return n > 0 ? NVML_ERROR_INSUFFICIENT_SIZE : NVML_SUCCESS;
    }
    if (*count < (unsigned)n) {
        *count = (unsigned)n;
        free(procs);
        return NVML_ERROR_INSUFFICIENT_SIZE;
    }
    for (i = 0; i < n; i++) {
        if (struct_v2) {
            nvmlProcessInfo_v2_t *e = &((nvmlProcessInfo_v2_t *)infos)[i];
            e->pid = procs[i].pid;
            e->usedGpuMemory = procs[i].used;
            e->gpuInstanceId = FAKE_INSTANCE_ID;
            e->computeInstanceId = FAKE_INSTANCE_ID;
        } else {
            nvmlProcessInfo_v1_t *e = &((nvmlProcessInfo_v1_t *)infos)[i];
            e->pid = procs[i].pid;
            e->usedGpuMemory = procs[i].used;
        }
    }
    *count = (unsigned)n;
    free(procs);
    return NVML_SUCCESS;
}

/* ---- the exported symbols ---- */

int nvmlInit_v2(void)
{
    FState *st = NULL;
    if (load_state(&st) != 0)
        return NVML_ERROR_UNKNOWN;
    fstate_free(st);
    atomic_store(&g_initialized, 1);
    return NVML_SUCCESS;
}

int nvmlInit(void)
{
    return nvmlInit_v2();
}

int nvmlShutdown(void)
{
    atomic_store(&g_initialized, 0);
    return NVML_SUCCESS;
}

const char *nvmlErrorString(int rc)
{
    switch (rc) {
    case NVML_SUCCESS: return "no error";
    case NVML_ERROR_UNINITIALIZED: return "uninitialized NVML state";
    case NVML_ERROR_INVALID_ARGUMENT: return "one or more arguments are invalid";
    case NVML_ERROR_NOT_SUPPORTED: return "the function is not supported for this device or system";
    case NVML_ERROR_NOT_FOUND: return "the value does not match a valid device";
    case NVML_ERROR_INSUFFICIENT_SIZE: return "the supplied buffer is not large enough";
    default: return "unknown error";
    }
}

int nvmlSystemGetDriverVersion(char *version, unsigned int length)
{
    size_t n = strlen(FAKE_DRIVER_VERSION);
    REQUIRE_INIT();
    if (version == NULL)
        return NVML_ERROR_INVALID_ARGUMENT;
    if (n + 1 > (size_t)length)
        return NVML_ERROR_INSUFFICIENT_SIZE;
    memcpy(version, FAKE_DRIVER_VERSION, n + 1);
    return NVML_SUCCESS;
}

int nvmlSystemGetCudaDriverVersion_v2(int *cudaDriverVersion)
{
    REQUIRE_INIT();
    if (cudaDriverVersion == NULL)
        return NVML_ERROR_INVALID_ARGUMENT;
    *cudaDriverVersion = FAKE_CUDA_DRIVER_VERSION;
    return NVML_SUCCESS;
}

/* the same signature the bindings declare for the legacy symbol
 * (nvml-wrapper-sys 0.10 bindings.rs): an int* out, not nothing */
int nvmlSystemGetCudaDriverVersion(int *cudaDriverVersion)
{
    return nvmlSystemGetCudaDriverVersion_v2(cudaDriverVersion);
}

int nvmlDeviceGetCount_v2(unsigned int *deviceCount)
{
    FState *st = NULL;
    int rc;
    REQUIRE_INIT();
    if (deviceCount == NULL)
        return NVML_ERROR_INVALID_ARGUMENT;
    rc = load_state(&st);
    if (rc != NVML_SUCCESS)
        return rc;
    *deviceCount = (unsigned int)st->ncards;
    fstate_free(st);
    return NVML_SUCCESS;
}

int nvmlDeviceGetCount(unsigned int *deviceCount)
{
    return nvmlDeviceGetCount_v2(deviceCount);
}

int nvmlDeviceGetHandleByIndex_v2(unsigned int index, nvmlDevice_t *device)
{
    FState *st = NULL;
    int rc;
    REQUIRE_INIT();
    if (device == NULL)
        return NVML_ERROR_INVALID_ARGUMENT;
    rc = load_state(&st);
    if (rc != NVML_SUCCESS)
        return rc;
    if (index >= (unsigned int)st->ncards) {
        fstate_free(st);
        return NVML_ERROR_INVALID_ARGUMENT;
    }
    *device = handle_of((int)index);
    fstate_free(st);
    return NVML_SUCCESS;
}

int nvmlDeviceGetHandleByIndex(unsigned int index, nvmlDevice_t *device)
{
    return nvmlDeviceGetHandleByIndex_v2(index, device);
}

int nvmlDeviceGetHandleByUUID(const char *uuid, nvmlDevice_t *device)
{
    FState *st = NULL;
    int i, rc;
    REQUIRE_INIT();
    if (uuid == NULL || device == NULL)
        return NVML_ERROR_INVALID_ARGUMENT;
    rc = load_state(&st);
    if (rc != NVML_SUCCESS)
        return rc;
    for (i = 0; i < st->ncards; i++) {
        if (st->cards[i].token[0] != '\0' && strcmp(st->cards[i].token, uuid) == 0) {
            *device = handle_of(i);
            fstate_free(st);
            return NVML_SUCCESS;
        }
    }
    fstate_free(st);
    return NVML_ERROR_NOT_FOUND;
}

int nvmlDeviceGetHandleByPciBusId_v2(const char *pciBusId, nvmlDevice_t *device)
{
    FState *st = NULL;
    int i, rc;
    nvmlPciInfo_t pci;
    REQUIRE_INIT();
    if (pciBusId == NULL || device == NULL)
        return NVML_ERROR_INVALID_ARGUMENT;
    rc = load_state(&st);
    if (rc != NVML_SUCCESS)
        return rc;
    for (i = 0; i < st->ncards; i++) {
        fill_pci(i, &pci);
        if (strcmp(pci.busId, pciBusId) == 0 || strcmp(pci.busIdLegacy, pciBusId) == 0) {
            *device = handle_of(i);
            fstate_free(st);
            return NVML_SUCCESS;
        }
    }
    fstate_free(st);
    return NVML_ERROR_NOT_FOUND;
}

int nvmlDeviceGetMemoryInfo(nvmlDevice_t device, nvmlMemory_t *memory)
{
    FState *st = NULL;
    unsigned idx;
    int rc;
    REQUIRE_INIT();
    if (memory == NULL)
        return NVML_ERROR_INVALID_ARGUMENT;
    rc = open_device(device, &st, &idx);
    if (rc != NVML_SUCCESS)
        return rc;
    card_memory(st, (int)idx, &memory->total, &memory->free, &memory->used);
    fstate_free(st);
    return NVML_SUCCESS;
}

int nvmlDeviceGetMemoryInfo_v2(nvmlDevice_t device, nvmlMemory_v2_t *memory)
{
    FState *st = NULL;
    unsigned idx;
    int rc;
    REQUIRE_INIT();
    if (memory == NULL)
        return NVML_ERROR_INVALID_ARGUMENT;
    /* exactly NVML_STRUCT_VERSION(Memory, 2) - sizeof(nvmlMemory_v2_t) |
     * (2 << 24), the value both routers send: the major and the low size field
     * are both checked, so a wrong-size variant is refused */
    if (memory->version != NVML_MEMORY_V2_VERSION)
        return NVML_ERROR_INVALID_ARGUMENT;
    rc = open_device(device, &st, &idx);
    if (rc != NVML_SUCCESS)
        return rc;
    memory->reserved = 0;
    card_memory(st, (int)idx, &memory->total, &memory->free, &memory->used);
    fstate_free(st);
    return NVML_SUCCESS;
}

int nvmlDeviceGetComputeRunningProcesses(nvmlDevice_t device, unsigned int *infoCount,
                                         nvmlProcessInfo_v1_t *infos)
{
    FState *st = NULL;
    unsigned idx;
    int rc;
    REQUIRE_INIT();
    if (infoCount == NULL)
        return NVML_ERROR_INVALID_ARGUMENT;
    rc = open_device(device, &st, &idx);
    if (rc != NVML_SUCCESS)
        return rc;
    rc = fill_processes(st, idx, infos, infoCount, 0);
    fstate_free(st);
    return rc;
}

int nvmlDeviceGetComputeRunningProcesses_v2(nvmlDevice_t device, unsigned int *infoCount,
                                            nvmlProcessInfo_v2_t *infos)
{
    FState *st = NULL;
    unsigned idx;
    int rc;
    REQUIRE_INIT();
    if (infoCount == NULL)
        return NVML_ERROR_INVALID_ARGUMENT;
    rc = open_device(device, &st, &idx);
    if (rc != NVML_SUCCESS)
        return rc;
    rc = fill_processes(st, idx, infos, infoCount, 1);
    fstate_free(st);
    return rc;
}

/* the v3 form nvml-wrapper and Basalt's vram.py call; the array is the v2 layout */
int nvmlDeviceGetComputeRunningProcesses_v3(nvmlDevice_t device, unsigned int *infoCount,
                                            nvmlProcessInfo_v2_t *infos)
{
    return nvmlDeviceGetComputeRunningProcesses_v2(device, infoCount, infos);
}

int nvmlDeviceGetUUID(nvmlDevice_t device, char *uuid, unsigned int length)
{
    FState *st = NULL;
    unsigned idx;
    size_t n;
    int rc;
    REQUIRE_INIT();
    if (uuid == NULL)
        return NVML_ERROR_INVALID_ARGUMENT;
    rc = open_device(device, &st, &idx);
    if (rc != NVML_SUCCESS)
        return rc;
    if (st->cards[idx].token[0] == '\0') {
        /* no identity to answer: NOT_SUPPORTED, so Flowtilla's kept-card
         * identity falls back to the PCI bus id instead of binding "" */
        fstate_free(st);
        return NVML_ERROR_NOT_SUPPORTED;
    }
    n = strlen(st->cards[idx].token);
    if (n + 1 > (size_t)length) {
        fstate_free(st);
        return NVML_ERROR_INSUFFICIENT_SIZE;
    }
    memcpy(uuid, st->cards[idx].token, n + 1);
    fstate_free(st);
    return NVML_SUCCESS;
}

int nvmlDeviceGetName(nvmlDevice_t device, char *name, unsigned int length)
{
    FState *st = NULL;
    char buf[STR_MAX];
    unsigned idx;
    size_t n;
    int rc;
    REQUIRE_INIT();
    if (name == NULL)
        return NVML_ERROR_INVALID_ARGUMENT;
    rc = open_device(device, &st, &idx);
    if (rc != NVML_SUCCESS)
        return rc;
    card_name(st, (int)idx, buf, sizeof(buf));
    n = strlen(buf);
    if (n + 1 > (size_t)length) {
        fstate_free(st);
        return NVML_ERROR_INSUFFICIENT_SIZE;
    }
    memcpy(name, buf, n + 1);
    fstate_free(st);
    return NVML_SUCCESS;
}

static int pci_call(nvmlDevice_t device, nvmlPciInfo_t *pci)
{
    FState *st = NULL;
    unsigned idx;
    int rc;
    REQUIRE_INIT();
    if (pci == NULL)
        return NVML_ERROR_INVALID_ARGUMENT;
    rc = open_device(device, &st, &idx);
    if (rc != NVML_SUCCESS)
        return rc;
    fill_pci((int)idx, pci);
    fstate_free(st);
    return NVML_SUCCESS;
}

int nvmlDeviceGetPciInfo(nvmlDevice_t device, nvmlPciInfo_t *pci)
{
    return pci_call(device, pci);
}

int nvmlDeviceGetPciInfo_v2(nvmlDevice_t device, nvmlPciInfo_t *pci)
{
    return pci_call(device, pci);
}

int nvmlDeviceGetPciInfo_v3(nvmlDevice_t device, nvmlPciInfo_t *pci)
{
    return pci_call(device, pci);
}

#define DEVICE_UINT_CALL(name, expr)                                                    \
    int name(nvmlDevice_t device, unsigned int *out)                                    \
    {                                                                                   \
        FState *st = NULL;                                                              \
        unsigned idx;                                                                   \
        int rc;                                                                         \
        REQUIRE_INIT();                                                                 \
        if (out == NULL)                                                                \
            return NVML_ERROR_INVALID_ARGUMENT;                                         \
        rc = open_device(device, &st, &idx);                                            \
        if (rc != NVML_SUCCESS)                                                         \
            return rc;                                                                  \
        (void)idx;                                                                      \
        *out = (expr);                                                                  \
        fstate_free(st);                                                                \
        return NVML_SUCCESS;                                                            \
    }

DEVICE_UINT_CALL(nvmlDeviceGetPowerUsage, FAKE_POWER_MW)
DEVICE_UINT_CALL(nvmlDeviceGetEnforcedPowerLimit, FAKE_POWER_LIMIT_MW)
DEVICE_UINT_CALL(nvmlDeviceGetCurrPcieLinkGeneration, FAKE_PCIE_GEN_CURR)
DEVICE_UINT_CALL(nvmlDeviceGetMaxPcieLinkGeneration, FAKE_PCIE_GEN_MAX)
DEVICE_UINT_CALL(nvmlDeviceGetCurrPcieLinkWidth, FAKE_PCIE_WIDTH)

int nvmlDeviceGetTemperature(nvmlDevice_t device, unsigned int sensorType, unsigned int *temp)
{
    FState *st = NULL;
    unsigned idx;
    int rc;
    REQUIRE_INIT();
    if (temp == NULL)
        return NVML_ERROR_INVALID_ARGUMENT;
    if (sensorType != 0) /* NVML_TEMPERATURE_GPU */
        return NVML_ERROR_NOT_SUPPORTED;
    rc = open_device(device, &st, &idx);
    if (rc != NVML_SUCCESS)
        return rc;
    (void)idx;
    fstate_free(st);
    *temp = FAKE_TEMP_C;
    return NVML_SUCCESS;
}

int nvmlDeviceGetPcieThroughput(nvmlDevice_t device, unsigned int counter, unsigned int *value)
{
    FState *st = NULL;
    unsigned idx;
    int rc;
    REQUIRE_INIT();
    if (value == NULL)
        return NVML_ERROR_INVALID_ARGUMENT;
    if (counter != 0 && counter != 1) /* TX, RX */
        return NVML_ERROR_NOT_SUPPORTED;
    rc = open_device(device, &st, &idx);
    if (rc != NVML_SUCCESS)
        return rc;
    (void)idx;
    fstate_free(st);
    *value = FAKE_PCIE_KBPS;
    return NVML_SUCCESS;
}

int nvmlDeviceGetClockInfo(nvmlDevice_t device, unsigned int type, unsigned int *clock)
{
    FState *st = NULL;
    unsigned idx;
    int rc;
    REQUIRE_INIT();
    if (clock == NULL)
        return NVML_ERROR_INVALID_ARGUMENT;
    if (type != 1 && type != 2) /* NVML_CLOCK_SM, NVML_CLOCK_MEM */
        return NVML_ERROR_NOT_SUPPORTED;
    rc = open_device(device, &st, &idx);
    if (rc != NVML_SUCCESS)
        return rc;
    (void)idx;
    fstate_free(st);
    *clock = (type == 1) ? FAKE_CLOCK_SM_MHZ : FAKE_CLOCK_MEM_MHZ;
    return NVML_SUCCESS;
}

int nvmlDeviceGetUtilizationRates(nvmlDevice_t device, nvmlUtilization_t *utilization)
{
    FState *st = NULL;
    unsigned idx;
    int rc;
    REQUIRE_INIT();
    if (utilization == NULL)
        return NVML_ERROR_INVALID_ARGUMENT;
    rc = open_device(device, &st, &idx);
    if (rc != NVML_SUCCESS)
        return rc;
    (void)idx;
    fstate_free(st);
    utilization->gpu = 0;
    utilization->memory = 0;
    return NVML_SUCCESS;
}

static int reasons_call(nvmlDevice_t device, unsigned long long *reasons)
{
    FState *st = NULL;
    unsigned idx;
    int rc;
    REQUIRE_INIT();
    if (reasons == NULL)
        return NVML_ERROR_INVALID_ARGUMENT;
    rc = open_device(device, &st, &idx);
    if (rc != NVML_SUCCESS)
        return rc;
    (void)idx;
    fstate_free(st);
    *reasons = FAKE_THROTTLE_BITS;
    return NVML_SUCCESS;
}

int nvmlDeviceGetCurrentClocksEventReasons(nvmlDevice_t device, unsigned long long *reasons)
{
    return reasons_call(device, reasons);
}

int nvmlDeviceGetCurrentClocksThrottleReasons(nvmlDevice_t device, unsigned long long *reasons)
{
    return reasons_call(device, reasons);
}
