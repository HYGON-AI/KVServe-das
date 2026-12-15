#include <Python.h>
#include <cstdint>

// Called via PyDLL. The GIL stays held while reading the private decoded list.
// The existing PacketFrames completion fence owns the mapped descriptor buffer.
extern "C" int kvserve_prepare_frame(PyObject* lengths, std::int64_t* output,
                                      int count, int capacity, int omitted_bytes,
                                      std::int64_t wire_size) {
    if (!PyList_CheckExact(lengths) || PyList_GET_SIZE(lengths) != count ||
        count <= 0 || !output || capacity < 15864 || omitted_bytes < 0 ||
        omitted_bytes >= 15864 || wire_size <= 0) {
        return -1;
    }
    std::int64_t offset = 0;
    int max_length = 0;
    for (int i = 0; i < count; ++i) {
        PyObject* item = PyList_GET_ITEM(lengths, i);
        if (!PyLong_CheckExact(item)) return -1;
        const long long length = PyLong_AsLongLong(item);
        if (length == -1 && PyErr_Occurred()) {
            PyErr_Clear();
            return -1;
        }
        if (length < 15864 || length > capacity || length - omitted_bytes > wire_size - offset) {
            return -1;
        }
        output[2 * i] = length;
        output[2 * i + 1] = offset;
        offset += length - omitted_bytes;
        if (length > max_length) max_length = static_cast<int>(length);
    }
    return offset == wire_size ? max_length : -1;
}
