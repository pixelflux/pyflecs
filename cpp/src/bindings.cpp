/* Copyright (c) 2022 Pixel Flux
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#include <cstring>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "world.hpp"
#include "entity.hpp"
#include "iter.hpp"
#include "query.hpp"
#include "table.hpp"

namespace py = pybind11;
using namespace pyflecs;

namespace {

inline void check_py_error() {
    if (PyErr_Occurred()) {
        throw py::error_already_set();
    }
}

void free_py_callback(void* ctx) {
    if (ctx == nullptr) return;
    if (Py_IsInitialized()) {
        py::gil_scoped_acquire gil;
        delete static_cast<py::function*>(ctx);
    }
}

void py_iter_trampoline(ecs_iter_t* it) {
    if (it == nullptr || it->callback_ctx == nullptr) return;
    py::gil_scoped_acquire gil;
    if (PyErr_Occurred()) return;
    auto* fn = static_cast<py::function*>(it->callback_ctx);
    try {
        pyflecs::iter py_it(it);
        (*fn)(py::cast(&py_it, py::return_value_policy::reference));
    } catch (py::error_already_set& e) {
        e.restore();
    }
}

void wrap_entity_set(entity* e, entity* c,
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> data)
{
    py::buffer_info info = data.request();
    e->set(*c, static_cast<size_t>(data.nbytes()), info.ptr);
    check_py_error();
}

py::object wrap_entity_get(entity* e, entity* c)
{
    auto ptr = reinterpret_cast<const uint8_t*>(e->get(*c));
    if (ptr == nullptr) {
        return py::none();
    }
    // Pass a dummy owner so pybind11 creates a zero-copy view without copying.
    // https://github.com/pybind/pybind11/issues/323
    py::str dummy;
    return py::array_t<uint8_t>(c->size(), ptr, dummy);
}

py::object wrap_entity_ensure(entity* e, entity* c)
{
    auto ptr = reinterpret_cast<uint8_t*>(e->ensure(*c));
    if (ptr == nullptr) {
        return py::none();
    }
    check_py_error();
    py::str dummy;
    return py::array_t<uint8_t>(c->size(), ptr, dummy);
}

void wrap_entity_set_pair(entity* e, entity* first, entity* second,
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> data)
{
    py::buffer_info info = data.request();
    e->set_pair(*first, *second, static_cast<size_t>(data.nbytes()), info.ptr);
    check_py_error();
}

py::object wrap_entity_get_pair(entity* e, entity* first, entity* second)
{
    auto ptr = reinterpret_cast<const uint8_t*>(e->get_pair(*first, *second));
    if (ptr == nullptr) {
        return py::none();
    }
    uint32_t sz = first->size();
    if (sz == 0) {
        sz = second->size();
    }
    py::str dummy;
    return py::array_t<uint8_t>(sz, ptr, dummy);
}

void wrap_bulk_entity_add(bulk_entity_builder* builder, entity* c,
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> data)
{
    py::buffer_info info = data.request();
    builder->add(c->raw(), info.ptr);
}

py::array_t<uint8_t> wrap_iter_field(pyflecs::iter* it, int8_t idx)
{
    if (!it->field_is_set(idx)) {
        py::str dummy;
        return py::array_t<uint8_t>(0, nullptr, dummy);
    }
    size_t elem_size = it->field_size(idx);
    if (elem_size == 0) {
        py::str dummy;
        return py::array_t<uint8_t>(0, nullptr, dummy);
    }

    // Sparse / row fields must be accessed per-row via ecs_field_at_w_size.
    if (it->field_is_sparse(idx)) {
        int32_t count = it->count();
        py::array_t<uint8_t> out(static_cast<size_t>(count) * elem_size);
        uint8_t* dst = out.mutable_data();
        for (int32_t row = 0; row < count; ++row) {
            const void* src = it->get_field_at(idx, row);
            if (src != nullptr) {
                std::memcpy(dst + static_cast<size_t>(row) * elem_size, src, elem_size);
            } else {
                std::memset(dst + static_cast<size_t>(row) * elem_size, 0, elem_size);
            }
        }
        return out;
    }

    auto result = reinterpret_cast<const uint8_t*>(it->get_field_data(idx));
    size_t count = static_cast<size_t>(it->count());
    if (!it->field_is_self(idx)) {
        count = 1;
    }
    size_t size = count * elem_size;
    if (result == nullptr) {
        size = 0;
    }
    py::str dummy;
    return py::array_t<uint8_t>(size, result, dummy);
}

py::object wrap_iter_field_at(pyflecs::iter* it, int8_t idx, int32_t row)
{
    const void* ptr = it->get_field_at(idx, row);
    if (ptr == nullptr) {
        return py::none();
    }
    py::str dummy;
    return py::array_t<uint8_t>(
        it->field_size(idx), reinterpret_cast<const uint8_t*>(ptr), dummy);
}

// Flecs aborts the process on a dead or invalid entity id; raise a Python error instead.
static void require_alive(ecs_world_t* raw, ecs_entity_t e, const char* op)
{
    if (e == 0 || !ecs_is_alive(raw, e)) {
        throw std::runtime_error(std::string(op) + ": entity " + std::to_string(e) + " is not alive.");
    }
}

void wrap_world_bulk_delete(
    world* w,
    py::array_t<uint64_t, py::array::c_style | py::array::forcecast> ids)
{
    auto buf = ids.unchecked<1>();
    ecs_world_t* raw = w->raw();
    for (py::ssize_t i = 0; i < buf.shape(0); ++i) {
        require_alive(raw, static_cast<ecs_entity_t>(buf(i)), "bulk_delete");
        ecs_delete(raw, static_cast<ecs_entity_t>(buf(i)));
    }
    check_py_error();
}

void wrap_world_bulk_add(
    world* w,
    py::array_t<uint64_t, py::array::c_style | py::array::forcecast> ids,
    ecs_id_t comp_id)
{
    auto buf = ids.unchecked<1>();
    ecs_world_t* raw = w->raw();
    for (py::ssize_t i = 0; i < buf.shape(0); ++i) {
        require_alive(raw, static_cast<ecs_entity_t>(buf(i)), "bulk_add");
        ecs_add_id(raw, static_cast<ecs_entity_t>(buf(i)), comp_id);
    }
    check_py_error();
}

void wrap_world_bulk_remove(
    world* w,
    py::array_t<uint64_t, py::array::c_style | py::array::forcecast> ids,
    ecs_id_t comp_id)
{
    auto buf = ids.unchecked<1>();
    ecs_world_t* raw = w->raw();
    for (py::ssize_t i = 0; i < buf.shape(0); ++i) {
        require_alive(raw, static_cast<ecs_entity_t>(buf(i)), "bulk_remove");
        ecs_remove_id(raw, static_cast<ecs_entity_t>(buf(i)), comp_id);
    }
    check_py_error();
}

py::array_t<bool> wrap_world_bulk_has(
    world* w,
    py::array_t<uint64_t, py::array::c_style | py::array::forcecast> ids,
    ecs_id_t comp_id)
{
    auto buf = ids.unchecked<1>();
    py::ssize_t n = buf.shape(0);
    py::array_t<bool> out(n);
    bool* dst = out.mutable_data();
    ecs_world_t* raw = w->raw();
    for (py::ssize_t i = 0; i < n; ++i) {
        ecs_entity_t e = static_cast<ecs_entity_t>(buf(i));
        dst[i] = e != 0 && ecs_is_alive(raw, e) && ecs_has_id(raw, e, comp_id);
    }
    return out;
}

void wrap_world_bulk_set(
    world* w,
    py::array_t<uint64_t, py::array::c_style | py::array::forcecast> ids,
    entity* c,
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> data)
{
    auto buf = ids.unchecked<1>();
    py::ssize_t n = buf.shape(0);
    size_t elem_size = c->size();
    if (static_cast<size_t>(data.nbytes()) != static_cast<size_t>(n) * elem_size) {
        throw std::runtime_error("bulk_set data size does not match entity_ids count * component size.");
    }
    const uint8_t* src = data.data();
    ecs_world_t* raw = w->raw();
    ecs_entity_t cid = c->raw();
    for (py::ssize_t i = 0; i < n; ++i) {
        require_alive(raw, static_cast<ecs_entity_t>(buf(i)), "bulk_set");
        ecs_set_id(
            raw,
            static_cast<ecs_entity_t>(buf(i)),
            cid,
            elem_size,
            src + static_cast<size_t>(i) * elem_size);
    }
    check_py_error();
}

py::array_t<uint8_t> wrap_world_bulk_get(
    world* w,
    py::array_t<uint64_t, py::array::c_style | py::array::forcecast> ids,
    entity* c)
{
    auto buf = ids.unchecked<1>();
    py::ssize_t n = buf.shape(0);
    size_t elem_size = c->size();
    py::array_t<uint8_t> out(static_cast<size_t>(n) * elem_size);
    uint8_t* dst = out.mutable_data();
    ecs_world_t* raw = w->raw();
    ecs_entity_t cid = c->raw();
    for (py::ssize_t i = 0; i < n; ++i) {
        require_alive(raw, static_cast<ecs_entity_t>(buf(i)), "bulk_get");
        const void* ptr = ecs_get_id(raw, static_cast<ecs_entity_t>(buf(i)), cid);
        if (ptr == nullptr) {
            throw std::runtime_error("Entity in bulk_get does not have the requested component.");
        }
        std::memcpy(dst + static_cast<size_t>(i) * elem_size, ptr, elem_size);
    }
    return out;
}

py::array_t<uint64_t> wrap_iter_entity_ids(pyflecs::iter* it)
{
    const ecs_entity_t* ptr = it->entities_ptr();
    size_t count = (ptr != nullptr && it->count() > 0)
        ? static_cast<size_t>(it->count())
        : 0;
    py::str dummy;
    return py::array_t<uint64_t>(count, ptr, dummy);
}

py::object wrap_table_column(pyflecs::table* tbl, entity* c)
{
    auto ptr = reinterpret_cast<const uint8_t*>(tbl->get_column_data(c->raw()));
    if (ptr == nullptr) {
        return py::none();
    }
    size_t size = static_cast<size_t>(tbl->count()) * static_cast<size_t>(c->size());
    py::str dummy;
    return py::array_t<uint8_t>(size, ptr, dummy);
}

void wrap_world_set(world* w, entity* c,
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> data)
{
    wrap_entity_set(c, c, std::move(data));
}

py::object wrap_world_get(world* w, entity* c)
{
    return wrap_entity_get(c, c);
}

pyflecs::entity wrap_create_system(
    world* w,
    const std::string& name,
    const std::string& expr,
    const std::vector<ecs_term_t>& terms,
    ecs_entity_t phase,
    float interval,
    int32_t rate,
    bool immediate,
    py::function callback)
{
    ecs_system_desc_t desc{};
    if (!name.empty()) {
        ecs_entity_desc_t edesc{};
        edesc.name = name.c_str();
        desc.entity = ecs_entity_init(w->raw(), &edesc);
    }
    if (phase != 0) {
        desc.phase = phase;
    }

    if (!expr.empty()) {
        desc.query.expr = expr.c_str();
    }
    if (terms.size() > FLECS_TERM_COUNT_MAX) {
        throw std::runtime_error("Exceeded maximum number of system query terms.");
    }
    for (size_t idx = 0; idx < terms.size(); ++idx) {
        desc.query.terms[idx] = terms[idx];
    }

    desc.interval = interval;
    desc.rate = rate;
    desc.immediate = immediate;
    desc.callback = py_iter_trampoline;
    desc.callback_ctx = new py::function(std::move(callback));
    desc.callback_ctx_free = free_py_callback;

    ecs_entity_t sys_id = ecs_system_init(w->raw(), &desc);
    if (sys_id == 0) {
        throw std::runtime_error("System creation failed.");
    }
    check_py_error();
    return pyflecs::entity(w->raw(), sys_id);
}

pyflecs::entity wrap_create_observer(
    world* w,
    const std::string& name,
    const std::string& expr,
    const std::vector<ecs_term_t>& terms,
    const std::vector<ecs_entity_t>& events,
    bool yield_existing,
    py::function callback)
{
    ecs_observer_desc_t desc{};
    if (!name.empty()) {
        ecs_entity_desc_t edesc{};
        edesc.name = name.c_str();
        desc.entity = ecs_entity_init(w->raw(), &edesc);
    }

    if (!expr.empty()) {
        desc.query.expr = expr.c_str();
    }
    if (terms.size() > FLECS_TERM_COUNT_MAX) {
        throw std::runtime_error("Exceeded maximum number of observer query terms.");
    }
    for (size_t idx = 0; idx < terms.size(); ++idx) {
        desc.query.terms[idx] = terms[idx];
    }

    if (events.size() > FLECS_EVENT_DESC_MAX) {
        throw std::runtime_error("Exceeded maximum number of observer events.");
    }
    for (size_t idx = 0; idx < events.size(); ++idx) {
        desc.events[idx] = events[idx];
    }

    desc.yield_existing = yield_existing;
    desc.callback = py_iter_trampoline;
    desc.callback_ctx = new py::function(std::move(callback));
    desc.callback_ctx_free = free_py_callback;

    ecs_entity_t obs_id = ecs_observer_init(w->raw(), &desc);
    if (obs_id == 0) {
        throw std::runtime_error("Observer creation failed.");
    }
    check_py_error();
    return pyflecs::entity(w->raw(), obs_id);
}

py::dict wrap_world_info(world* w)
{
    const ecs_world_info_t* wi = w->info();
    py::dict d;
    if (!wi) return d;
    d["last_component_id"] = wi->last_component_id;
    d["delta_time_raw"] = wi->delta_time_raw;
    d["delta_time"] = wi->delta_time;
    d["time_scale"] = wi->time_scale;
    d["target_fps"] = wi->target_fps;
    d["frame_time_total"] = wi->frame_time_total;
    d["system_time_total"] = wi->system_time_total;
    d["emit_time_total"] = wi->emit_time_total;
    d["merge_time_total"] = wi->merge_time_total;
    d["rematch_time_total"] = wi->rematch_time_total;
    d["world_time_total"] = wi->world_time_total;
    d["frame_count_total"] = wi->frame_count_total;
    d["merge_count_total"] = wi->merge_count_total;
    d["eval_comp_monitors_total"] = wi->eval_comp_monitors_total;
    d["rematch_count_total"] = wi->rematch_count_total;
    d["id_create_total"] = wi->id_create_total;
    d["id_delete_total"] = wi->id_delete_total;
    d["table_create_total"] = wi->table_create_total;
    d["table_delete_total"] = wi->table_delete_total;
    d["systems_ran_total"] = wi->systems_ran_total;
    d["observers_ran_total"] = wi->observers_ran_total;
    d["queries_ran_total"] = wi->queries_ran_total;
    d["table_count"] = wi->table_count;
    d["tag_id_count"] = wi->tag_id_count;
    d["component_id_count"] = wi->component_id_count;
    d["pair_id_count"] = wi->pair_id_count;
    return d;
}

} // namespace

PYBIND11_MODULE(_flecs, m) {
    m.doc() = "Python bindings to Flecs 4.2 ECS library";

    m.attr("FLECS_VERSION_MAJOR") = FLECS_VERSION_MAJOR;
    m.attr("FLECS_VERSION_MINOR") = FLECS_VERSION_MINOR;
    m.attr("FLECS_VERSION_PATCH") = FLECS_VERSION_PATCH;

    // Term traversal / ref flags
    m.attr("EcsSelf") = EcsSelf;
    m.attr("EcsUp") = EcsUp;
    m.attr("EcsTrav") = EcsTrav;
    m.attr("EcsCascade") = EcsCascade;
    m.attr("EcsDesc") = EcsDesc;
    m.attr("EcsIsVariable") = EcsIsVariable;
    m.attr("EcsIsEntity") = EcsIsEntity;
    m.attr("EcsIsName") = EcsIsName;

    // Query flags
    m.attr("EcsQueryMatchPrefab") = EcsQueryMatchPrefab;
    m.attr("EcsQueryMatchDisabled") = EcsQueryMatchDisabled;
    m.attr("EcsQueryMatchEmptyTables") = EcsQueryMatchEmptyTables;
    m.attr("EcsQueryAllowUnresolvedByName") = EcsQueryAllowUnresolvedByName;
    m.attr("EcsQueryTableOnly") = EcsQueryTableOnly;
    m.attr("EcsQueryDetectChanges") = EcsQueryDetectChanges;
    m.attr("EcsQueryGroupByOrdered") = EcsQueryGroupByOrdered;
    m.attr("EcsQueryGroupByDesc") = EcsQueryGroupByDesc;

    py::enum_<ecs_inout_kind_t>(m, "ecs_inout_kind_t")
        .value("Default", ecs_inout_kind_t::EcsInOutDefault)
        .value("None_", ecs_inout_kind_t::EcsInOutNone)
        .value("Filter", ecs_inout_kind_t::EcsInOutFilter)
        .value("InOut", ecs_inout_kind_t::EcsInOut)
        .value("In", ecs_inout_kind_t::EcsIn)
        .value("Out", ecs_inout_kind_t::EcsOut)
        .export_values();

    py::enum_<ecs_oper_kind_t>(m, "ecs_oper_kind_t")
        .value("And", ecs_oper_kind_t::EcsAnd)
        .value("Or", ecs_oper_kind_t::EcsOr)
        .value("Not", ecs_oper_kind_t::EcsNot)
        .value("Optional", ecs_oper_kind_t::EcsOptional)
        .value("AndFrom", ecs_oper_kind_t::EcsAndFrom)
        .value("OrFrom", ecs_oper_kind_t::EcsOrFrom)
        .value("NotFrom", ecs_oper_kind_t::EcsNotFrom)
        .export_values();

    py::enum_<ecs_query_cache_kind_t>(m, "ecs_query_cache_kind_t")
        .value("Default", ecs_query_cache_kind_t::EcsQueryCacheDefault)
        .value("Auto", ecs_query_cache_kind_t::EcsQueryCacheAuto)
        .value("All", ecs_query_cache_kind_t::EcsQueryCacheAll)
        .value("NoCache", ecs_query_cache_kind_t::EcsQueryCacheNone)
        .export_values();

    py::class_<ecs_term_ref_t>(m, "ecs_term_ref_t")
        .def(py::init<>())
        .def_readwrite("id", &ecs_term_ref_t::id)
        ;

    py::class_<ecs_term_t>(m, "ecs_term_t")
        .def(py::init<>())
        .def_readwrite("id", &ecs_term_t::id)
        .def_readwrite("src", &ecs_term_t::src)
        .def_readwrite("first", &ecs_term_t::first)
        .def_readwrite("second", &ecs_term_t::second)
        .def_readwrite("trav", &ecs_term_t::trav)
        .def_readwrite("inout", &ecs_term_t::inout)
        .def_readwrite("oper", &ecs_term_t::oper)
        .def_readonly("field_index", &ecs_term_t::field_index)
        ;

    py::class_<ecs_query_count_t>(m, "ecs_query_count_t")
        .def_readonly("results", &ecs_query_count_t::results)
        .def_readonly("entities", &ecs_query_count_t::entities)
        .def_readonly("tables", &ecs_query_count_t::tables)
        ;

    py::class_<pyflecs::type>(m, "type")
        .def("string", &pyflecs::type::string)
        .def("length", &pyflecs::type::length)
        .def("ids", &pyflecs::type::ids)
        ;

    py::class_<pyflecs::id>(m, "id")
        .def("is_pair", &pyflecs::id::is_pair)
        .def("is_wildcard", &pyflecs::id::is_wildcard)
        .def("first", &pyflecs::id::first)
        .def("second", &pyflecs::id::second)
        .def("relation", &pyflecs::id::relation)
        .def("object", &pyflecs::id::object)
        .def("as_entity", &pyflecs::id::as_entity)
        .def("string", &pyflecs::id::string)
        .def("raw", &pyflecs::id::raw)
        ;

    py::class_<pyflecs::table>(m, "table")
        .def("is_valid", &pyflecs::table::is_valid)
        .def("count", &pyflecs::table::count)
        .def("type", &pyflecs::table::type)
        .def("has_id", &pyflecs::table::has_id)
        .def("get_column_index", &pyflecs::table::get_column_index)
        .def("column", &wrap_table_column, py::return_value_policy::reference)
        .def("generation", [](const pyflecs::table& t) { return pyflecs::generation_of(t.world_raw()); })
        .def("str", &pyflecs::table::str)
        ;

    py::class_<entity>(m, "entity")
        .def("is_alive", &entity::is_alive)
        .def("is_valid", &entity::is_valid)
        .def("destruct", [](entity& e) { e.destruct(); check_py_error(); })
        .def("clear", [](entity& e) { e.clear(); check_py_error(); })
        .def("name", &entity::name)
        .def("set_name", &entity::set_name)
        .def("symbol", &entity::symbol)
        .def("add", [](entity& e, const entity& c) { e.add(c); check_py_error(); })
        .def("add_id", [](entity& e, ecs_id_t eid) { e.add_id(eid); check_py_error(); })
        .def("set", &wrap_entity_set)
        .def("ensure", &wrap_entity_ensure, py::return_value_policy::reference)
        .def("modified", [](entity& e, const entity& c) { e.modified(c); check_py_error(); })
        .def("get", &wrap_entity_get, py::return_value_policy::reference)
        .def("remove", [](entity& e, const entity& c) { e.remove(c); check_py_error(); })
        .def("remove_id", [](entity& e, ecs_id_t eid) { e.remove_id(eid); check_py_error(); })
        .def("has", &entity::has)
        .def("has_id", &entity::has_id)
        .def("raw", &entity::raw)
        .def("size", &entity::size)
        .def("generation", [](const entity& e) { return pyflecs::generation_of(e.world()); })

        // Pairs
        .def("add_pair", [](entity& e, const entity& f, const entity& s) { e.add_pair(f, s); check_py_error(); })
        .def("remove_pair", [](entity& e, const entity& f, const entity& s) { e.remove_pair(f, s); check_py_error(); })
        .def("has_pair", &entity::has_pair)
        .def("set_pair", &wrap_entity_set_pair)
        .def("get_pair", &wrap_entity_get_pair, py::return_value_policy::reference)
        .def("target", &entity::target, py::arg("first"), py::arg("index") = 0)

        // Hierarchies
        .def("path", &entity::path, py::arg("sep") = ".", py::arg("prefix") = "")
        .def("add_child", [](entity& e, const entity& c) { e.add_child(c); check_py_error(); })
        .def("child_of", [](entity& e, const entity& p) { e.child_of(p); check_py_error(); })
        .def("parent", &entity::parent)
        .def("lookup", &entity::lookup)

        // Instancing / Prefabs
        .def("is_a", [](entity& e, const entity& b) { e.is_a(b); check_py_error(); })
        .def("auto_override", &entity::auto_override)

        // Enable / Disable
        .def("enable", &entity::enable)
        .def("disable", &entity::disable)
        .def("enabled", &entity::enabled)
        .def("enable_component", &entity::enable_component)
        .def("disable_component", &entity::disable_component)
        .def("is_enabled_component", &entity::is_enabled_component)

        // Cloning
        .def("clone", &entity::clone, py::arg("copy_value") = true)

        // Type & JSON
        .def("type", &entity::type)
        .def("to_json", &entity::to_json)
        .def("from_json", &entity::from_json)
        ;

    py::class_<pyflecs::iter>(m, "iter")
        .def("next", &iter::next)
        .def("fini", &iter::fini)
        .def("skip", &iter::skip)
        .def("set_group", &iter::set_group)
        .def("changed", &iter::changed)
        .def("count", &iter::count)
        .def("offset", &iter::offset)
        .def("field_count", &iter::field_count)
        .def("field_size", &iter::field_size)
        .def("field_is_self", &iter::field_is_self)
        .def("field_is_set", &iter::field_is_set)
        .def("field_is_readonly", &iter::field_is_readonly)
        .def("field_is_writeonly", &iter::field_is_writeonly)
        .def("field_is_sparse", &iter::field_is_sparse)
        .def("field_id", &iter::field_id)
        .def("field_src", &iter::field_src)
        .def("get_entity", &iter::get_entity)
        .def("entity_ids", &wrap_iter_entity_ids, py::return_value_policy::reference)
        .def("data", &wrap_iter_field, py::return_value_policy::reference)
        .def("field_at", &wrap_iter_field_at, py::return_value_policy::reference)
        .def("delta_time", &iter::delta_time)
        .def("delta_system_time", &iter::delta_system_time)
        .def("event", &iter::event)
        .def("event_id", &iter::event_id)
        .def("system", &iter::system)
        .def("table", &iter::table)
        .def("generation", [](const pyflecs::iter& it) { return pyflecs::generation_of(it.world_raw()); })
        ;

    py::class_<bulk_entity_builder>(m, "bulk_entity_builder")
        .def("build", &bulk_entity_builder::build)
        .def("build_ids", &bulk_entity_builder::build_ids)
        .def("count", &bulk_entity_builder::count)
        .def("add", &wrap_bulk_entity_add)
        .def("add_tag", &bulk_entity_builder::add_tag)
        ;

    py::class_<query>(m, "query")
        .def("iter", &query::iter)
        .def("term_count", &query::term_count)
        .def("field_count", &query::field_count)
        .def("term", &query::term)
        .def("count", &query::count)
        .def("is_true", &query::is_true)
        .def("changed", &query::changed)
        .def("str", &query::str)
        .def("plan", &query::plan)
        ;

    py::class_<world>(m, "world")
        .def(py::init<>())
        .def("entity", py::overload_cast<>(&world::entity))
        .def("entity", py::overload_cast<const std::string&>(&world::entity))
        .def("entity", py::overload_cast<const pyflecs::entity&>(&world::entity))
        .def("entity_w_id", &world::entity_w_id)
        .def("prefab", &world::prefab, py::arg("name") = "")
        .def("bulk_entity_w_id", &world::bulk_entity_w_id)
        .def("bulk_ids_w_id", &world::bulk_ids_w_id)
        .def("bulk_entity_builder", &world::bulk_entity_builder)
        .def("bulk_delete", &wrap_world_bulk_delete)
        .def("bulk_add", &wrap_world_bulk_add)
        .def("bulk_remove", &wrap_world_bulk_remove)
        .def("bulk_has", &wrap_world_bulk_has)
        .def("bulk_set", &wrap_world_bulk_set)
        .def("bulk_get", &wrap_world_bulk_get)
        .def("lookup", &world::lookup)
        .def("lookup_path", &world::lookup_path)
        .def("lookup_symbol", &world::lookup_symbol)
        .def("lookup_by_id", &world::lookup_by_id)
        .def("component", &world::component)
        .def("tag", &world::tag)
        .def("create_query", &world::create_query,
            py::arg("name"),
            py::arg("expr"),
            py::arg("cache_kind"),
            py::arg("flags"),
            py::arg("terms"),
            py::arg("group_by") = 0)
        .def("each_id", &world::each_id)
        .def("children", &world::children)
        .def("set", &wrap_world_set)
        .def("get", &wrap_world_get, py::return_value_policy::reference)
        .def("generation", [](const world& w) { return pyflecs::generation_of(w.raw()); })

        // Staging / Readonly / Deferred execution
        .def("readonly_begin", &world::readonly_begin, py::arg("multi_threaded") = false)
        .def("readonly_end", [](world& w) { w.readonly_end(); check_py_error(); })
        .def("is_readonly", &world::is_readonly)
        .def("merge", [](world& w) { w.merge(); check_py_error(); })
        .def("get_stage", &world::get_stage, py::arg("stage_id") = 0)
        .def("get_stage_count", &world::get_stage_count)
        .def("set_stage_count", &world::set_stage_count)
        .def("is_stage", &world::is_stage)

        // Scopes
        .def("set_scope", &world::set_scope)
        .def("get_scope", &world::get_scope)

        // Bulk world operations
        .def("delete_with", [](world& w, ecs_id_t eid) { w.delete_with(eid); check_py_error(); })
        .def("remove_all", [](world& w, ecs_id_t eid) { w.remove_all(eid); check_py_error(); })
        .def("count_id", &world::count_id)
        .def("dim", &world::dim)

        // Systems & Observers & Progress
        .def("create_system", &wrap_create_system,
            py::arg("name"),
            py::arg("expr"),
            py::arg("terms"),
            py::arg("phase"),
            py::arg("interval"),
            py::arg("rate"),
            py::arg("immediate"),
            py::arg("callback"))
        .def("create_observer", &wrap_create_observer,
            py::arg("name"),
            py::arg("expr"),
            py::arg("terms"),
            py::arg("events"),
            py::arg("yield_existing"),
            py::arg("callback"))
        .def("progress", [](world& w, float dt) { bool r = w.progress(dt); check_py_error(); return r; },
            py::arg("delta_time") = 0.0f)
        .def("run_system", [](world& w, const entity& sys, float dt) { w.run_system(sys, dt); check_py_error(); },
            py::arg("system"), py::arg("delta_time") = 0.0f)
        .def("set_pipeline", &world::set_pipeline)
        .def("get_pipeline", &world::get_pipeline)
        .def("set_target_fps", &world::set_target_fps)
        .def("set_time_scale", &world::set_time_scale)
        .def("quit", &world::quit)
        .def("should_quit", &world::should_quit)
        .def("get_tick", &world::get_tick)
        .def("delta_time", &world::delta_time)
        .def("info", &wrap_world_info)
        .def("emit", [](world& w, ecs_entity_t ev, ecs_id_t id, const entity& e) { w.emit(ev, id, e); check_py_error(); })

        // JSON
        .def("to_json", &world::to_json)
        .def("from_json", &world::from_json)

        // Pair helper
        .def("pair", [](world* w, entity* e, entity* other) {
            return pyflecs::entity(w->raw(), ecs_pair(e->raw(), other->raw()));
        })

        // Built-in entities, relationships, traits, events, and phases
        .def("EcsPrefab", [](world* w) { return pyflecs::entity(w->raw(), EcsPrefab); })
        .def("EcsIsA", [](world* w) { return pyflecs::entity(w->raw(), EcsIsA); })
        .def("EcsChildOf", [](world* w) { return pyflecs::entity(w->raw(), EcsChildOf); })
        .def("EcsDependsOn", [](world* w) { return pyflecs::entity(w->raw(), EcsDependsOn); })
        .def("EcsWildcard", [](world* w) { return pyflecs::entity(w->raw(), EcsWildcard); })
        .def("EcsAny", [](world* w) { return pyflecs::entity(w->raw(), EcsAny); })
        .def("EcsDisabled", [](world* w) { return pyflecs::entity(w->raw(), EcsDisabled); })

        // Component & relationship traits
        .def("EcsExclusive", [](world* w) { return pyflecs::entity(w->raw(), EcsExclusive); })
        .def("EcsSymmetric", [](world* w) { return pyflecs::entity(w->raw(), EcsSymmetric); })
        .def("EcsTransitive", [](world* w) { return pyflecs::entity(w->raw(), EcsTransitive); })
        .def("EcsReflexive", [](world* w) { return pyflecs::entity(w->raw(), EcsReflexive); })
        .def("EcsTraversable", [](world* w) { return pyflecs::entity(w->raw(), EcsTraversable); })
        .def("EcsAcyclic", [](world* w) { return pyflecs::entity(w->raw(), EcsAcyclic); })
        .def("EcsCanToggle", [](world* w) { return pyflecs::entity(w->raw(), EcsCanToggle); })
        .def("EcsOnDelete", [](world* w) { return pyflecs::entity(w->raw(), EcsOnDelete); })
        .def("EcsOnDeleteTarget", [](world* w) { return pyflecs::entity(w->raw(), EcsOnDeleteTarget); })
        .def("EcsDelete", [](world* w) { return pyflecs::entity(w->raw(), EcsDelete); })
        .def("EcsRemove", [](world* w) { return pyflecs::entity(w->raw(), EcsRemove); })
        .def("EcsPanic", [](world* w) { return pyflecs::entity(w->raw(), EcsPanic); })
        .def("EcsOnInstantiate", [](world* w) { return pyflecs::entity(w->raw(), EcsOnInstantiate); })
        .def("EcsCopy", [](world* w) { return pyflecs::entity(w->raw(), EcsCopy); })
        .def("EcsInherit", [](world* w) { return pyflecs::entity(w->raw(), EcsInherit); })
        .def("EcsDontInherit", [](world* w) { return pyflecs::entity(w->raw(), EcsDontInherit); })
        .def("EcsInheritable", [](world* w) { return pyflecs::entity(w->raw(), EcsInheritable); })
        .def("EcsSingleton", [](world* w) { return pyflecs::entity(w->raw(), EcsSingleton); })
        .def("EcsSparse", [](world* w) { return pyflecs::entity(w->raw(), EcsSparse); })
        .def("EcsDontFragment", [](world* w) { return pyflecs::entity(w->raw(), EcsDontFragment); })
        .def("EcsPairIsTag", [](world* w) { return pyflecs::entity(w->raw(), EcsPairIsTag); })
        .def("EcsFinal", [](world* w) { return pyflecs::entity(w->raw(), EcsFinal); })
        .def("EcsOneOf", [](world* w) { return pyflecs::entity(w->raw(), EcsOneOf); })
        .def("EcsOrderedChildren", [](world* w) { return pyflecs::entity(w->raw(), EcsOrderedChildren); })

        // Built-in events
        .def("EcsOnAdd", [](world* w) { return pyflecs::entity(w->raw(), EcsOnAdd); })
        .def("EcsOnRemove", [](world* w) { return pyflecs::entity(w->raw(), EcsOnRemove); })
        .def("EcsOnSet", [](world* w) { return pyflecs::entity(w->raw(), EcsOnSet); })
        .def("EcsMonitor", [](world* w) { return pyflecs::entity(w->raw(), EcsMonitor); })
        .def("EcsOnTableCreate", [](world* w) { return pyflecs::entity(w->raw(), EcsOnTableCreate); })
        .def("EcsOnTableDelete", [](world* w) { return pyflecs::entity(w->raw(), EcsOnTableDelete); })

        // Built-in pipeline phases
        .def("EcsOnLoad", [](world* w) { return pyflecs::entity(w->raw(), EcsOnLoad); })
        .def("EcsPostLoad", [](world* w) { return pyflecs::entity(w->raw(), EcsPostLoad); })
        .def("EcsPreUpdate", [](world* w) { return pyflecs::entity(w->raw(), EcsPreUpdate); })
        .def("EcsOnUpdate", [](world* w) { return pyflecs::entity(w->raw(), EcsOnUpdate); })
        .def("EcsOnValidate", [](world* w) { return pyflecs::entity(w->raw(), EcsOnValidate); })
        .def("EcsPostUpdate", [](world* w) { return pyflecs::entity(w->raw(), EcsPostUpdate); })
        .def("EcsPreStore", [](world* w) { return pyflecs::entity(w->raw(), EcsPreStore); })
        .def("EcsOnStore", [](world* w) { return pyflecs::entity(w->raw(), EcsOnStore); })
        ;
}
