#include <Python.h>
#include <cstdint>

// Packet127's decompressed scratch contains fixed-capacity packet slots.
// Keep destination bounds checks even though the caller validated the frame.
extern "C" int kvserve_prepare_pairs(PyObject* rows, std::int64_t* pairs,
                                      int count, std::int64_t blocks,
                                      std::int64_t capacity) {
    if (!PyList_CheckExact(rows) || PyList_GET_SIZE(rows) != count ||
        count <= 0 || count > 512 || !pairs || blocks <= 0 || capacity <= 0) {
        return -1;
    }
    for (int i = 0; i < count; ++i) {
        PyObject* item = PyList_GET_ITEM(rows, i);
        if (!PyLong_CheckExact(item)) return -1;
        const auto page = PyLong_AsLongLong(item);
        if (page == -1 && PyErr_Occurred()) PyErr_Clear();
        if (page < 0 || page >= blocks) return -1;
        pairs[2 * i] = i * capacity;
        pairs[2 * i + 1] = page;
    }
    return count;
}
