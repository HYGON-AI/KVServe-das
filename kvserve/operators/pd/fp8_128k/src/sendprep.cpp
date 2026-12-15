#include <Python.h>
#include <cstdint>

// PyDLL holds the GIL. Return 0 to let the original path handle non-built-in
// integer inputs, or -1 for an invalid count or a known out-of-range integer.
extern "C" int kvserve_bulk_rows(PyObject* rows, std::int64_t* dest, int limit,
                                std::int64_t blocks) {
    if (!PyList_CheckExact(rows)) return 0;
    const Py_ssize_t count = PyList_GET_SIZE(rows);
    if (count <= 0 || count > limit || !dest) return -1;
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject* item = PyList_GET_ITEM(rows, i);
        if (!PyLong_CheckExact(item)) return 0;
        const auto row = PyLong_AsLongLong(item);
        if (row == -1 && PyErr_Occurred()) PyErr_Clear();
        if (row < 0 || row >= blocks) return -1;
        dest[i] = row;
    }
    for (Py_ssize_t i = count; i < ((count + 3) / 4) * 4; ++i) dest[i] = dest[count - 1];
    return static_cast<int>(count);
}

extern "C" int kvserve_bulk_sizes(const int* lengths, PyObject* sizes, int count, int capacity) {
    if (!lengths || !PyList_CheckExact(sizes) || PyList_GET_SIZE(sizes) != count ||
        count <= 0 || count > 512) return -1;
    for (int i = 0; i < count; ++i) {
        const int size = lengths[i];
        if (size < 15864 || size > capacity) return -1;
        PyObject* value = PyLong_FromLong(size);
        if (!value || PyList_SetItem(sizes, i, value) < 0) return -1;
    }
    return count;
}
