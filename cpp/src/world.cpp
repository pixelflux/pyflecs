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

#include "world.hpp"

#include <stdexcept>

using namespace pyflecs;

world::world()
    : mHandle(std::make_shared<world_handle>()) {}

world::world(ecs_world_t* stage)
    : mHandle(std::make_shared<world_handle>(stage, false)) {}

world::~world() = default;

pyflecs::entity world::entity() {
    return pyflecs::entity(raw(), ecs_new(raw()));
}

pyflecs::entity world::entity(const std::string& name) {
    ecs_entity_desc_t desc{};
    desc.name = name.c_str();
    return pyflecs::entity(raw(), ecs_entity_init(raw(), &desc));
}

pyflecs::entity world::entity(const pyflecs::entity& c) {
    return pyflecs::entity(raw(), ecs_new_w_id(raw(), c.raw()));
}

pyflecs::entity world::entity_w_id(ecs_id_t eid) {
    return pyflecs::entity(raw(), ecs_new_w_id(raw(), eid));
}

pyflecs::entity world::prefab(const std::string& name) {
    ecs_entity_desc_t desc{};
    if (!name.empty()) {
        desc.name = name.c_str();
    }
    ecs_entity_t e = ecs_entity_init(raw(), &desc);
    ecs_add_id(raw(), e, EcsPrefab);
    return pyflecs::entity(raw(), e);
}

std::vector<ecs_entity_t> world::bulk_ids_w_id(ecs_id_t eid, int32_t count) {
    const ecs_entity_t* result = ecs_bulk_new_w_id(raw(), eid, count);
    if (result == nullptr) {
        throw std::runtime_error("Error on bulk creation with ID.");
    }
    return std::vector<ecs_entity_t>(result, result + count);
}

std::vector<pyflecs::entity> world::bulk_entity_w_id(ecs_id_t eid, int32_t count) {
    auto ids = bulk_ids_w_id(eid, count);
    std::vector<pyflecs::entity> entities;
    entities.reserve(ids.size());
    for (ecs_entity_t id_val : ids) {
        entities.emplace_back(raw(), id_val);
    }
    return entities;
}

pyflecs::bulk_entity_builder world::bulk_entity_builder(int32_t count) {
    return pyflecs::bulk_entity_builder(raw(), count);
}

pyflecs::entity world::lookup(const std::string& name) const {
    return pyflecs::entity(raw(), ecs_lookup(raw(), name.c_str()));
}

pyflecs::entity world::lookup_path(const std::string& name) const {
    return pyflecs::entity(raw(), ecs_lookup_path_w_sep(
        raw(), 0, name.c_str(), ".", nullptr, true));
}

pyflecs::entity world::lookup_symbol(const std::string& symbol) const {
    return pyflecs::entity(raw(), ecs_lookup_symbol(raw(), symbol.c_str(), true, true));
}

pyflecs::id world::lookup_by_id(ecs_id_t eid) const {
    return pyflecs::id(raw(), eid);
}

pyflecs::entity world::component(const std::string& name, size_t size, size_t alignment) {
    ecs_entity_desc_t ent_desc{};
    ent_desc.name = name.c_str();
    ent_desc.symbol = name.c_str();
    ent_desc.use_low_id = true;
    ecs_entity_t ent_id = ecs_entity_init(raw(), &ent_desc);
    if (ent_id == 0) {
        throw std::runtime_error("Component entity could not be created.");
    }

    ecs_component_desc_t desc{};
    desc.entity = ent_id;
    desc.type.size = static_cast<ecs_size_t>(size);
    desc.type.alignment = static_cast<ecs_size_t>(alignment);
    ecs_entity_t component_id = ecs_component_init(raw(), &desc);
    if (component_id == 0) {
        throw std::runtime_error("Component could not be created.");
    }
    return pyflecs::entity(raw(), component_id);
}

pyflecs::entity world::tag(const std::string& name) {
    ecs_entity_desc_t ent_desc{};
    ent_desc.name = name.c_str();
    ent_desc.symbol = name.c_str();
    ent_desc.use_low_id = true;
    ecs_entity_t tag_id = ecs_entity_init(raw(), &ent_desc);
    if (tag_id == 0) {
        throw std::runtime_error("Tag could not be created.");
    }
    return pyflecs::entity(raw(), tag_id);
}

pyflecs::query world::create_query(
    const std::string& name,
    const std::string& expr,
    ecs_query_cache_kind_t cache_kind,
    ecs_flags32_t flags,
    const std::vector<ecs_term_t>& terms,
    ecs_id_t group_by)
{
    ecs_query_desc_t desc{};
    if (!name.empty()) {
        ecs_entity_desc_t edesc{};
        edesc.name = name.c_str();
        desc.entity = ecs_entity_init(raw(), &edesc);
    }
    if (!expr.empty()) {
        desc.expr = expr.c_str();
    }
    desc.cache_kind = cache_kind;
    desc.flags = flags;
    if (group_by != 0) {
        desc.group_by = group_by;
    }

    if (terms.size() > FLECS_TERM_COUNT_MAX) {
        throw std::runtime_error("Exceeded maximum number of query terms.");
    }
    for (size_t idx = 0; idx < terms.size(); ++idx) {
        desc.terms[idx] = terms[idx];
    }

    ecs_query_t* q = ecs_query_init(raw(), &desc);
    if (q == nullptr) {
        throw std::runtime_error("Query creation failed.");
    }
    return pyflecs::query(mHandle, q);
}

pyflecs::iter world::each_id(ecs_id_t eid) {
    return pyflecs::iter(ecs_each_id(raw(), eid));
}

pyflecs::iter world::children(const pyflecs::entity& parent) {
    return pyflecs::iter(ecs_children(raw(), parent.raw()));
}

bool world::readonly_begin(bool multi_threaded) {
    return ecs_readonly_begin(raw(), multi_threaded);
}

void world::readonly_end() {
    ecs_readonly_end(raw());
}

bool world::is_readonly() const {
    return ecs_stage_is_readonly(raw());
}

void world::merge() {
    ecs_merge(raw());
}

pyflecs::world world::get_stage(int32_t stage_id) {
    return pyflecs::world(ecs_get_stage(raw(), stage_id));
}

int32_t world::get_stage_count() const {
    return ecs_get_stage_count(raw());
}

void world::set_stage_count(int32_t stages) {
    ecs_set_stage_count(raw(), stages);
}

bool world::is_stage() const {
    return ecs_is_stage(raw());
}

pyflecs::entity world::set_scope(const pyflecs::entity& scope) {
    return pyflecs::entity(raw(), ecs_set_scope(raw(), scope.raw()));
}

pyflecs::entity world::get_scope() const {
    return pyflecs::entity(raw(), ecs_get_scope(raw()));
}

void world::delete_with(ecs_id_t eid) {
    ecs_delete_with(raw(), eid);
}

void world::remove_all(ecs_id_t eid) {
    // ecs_remove_all walks tables, so it misses DontFragment (sparse) ids, which live outside the tables: find their
    // holders with a query and remove the id from each.
    if (!ECS_IS_PAIR(eid) && ecs_is_alive(raw(), eid) && ecs_has_id(raw(), eid, EcsDontFragment)) {
        ecs_query_desc_t desc{};
        desc.terms[0].id = eid;
        desc.cache_kind = EcsQueryCacheNone;
        ecs_query_t* q = ecs_query_init(raw(), &desc);
        if (q == nullptr) {
            throw std::runtime_error("remove_all: could not query the holders of a DontFragment id.");
        }
        std::vector<ecs_entity_t> holders;
        ecs_iter_t it = ecs_query_iter(raw(), q);
        while (ecs_query_next(&it)) {
            holders.insert(holders.end(), it.entities, it.entities + it.count);
        }
        ecs_query_fini(q);
        for (ecs_entity_t e : holders) {
            ecs_remove_id(raw(), e, eid);
        }
        return;
    }
    ecs_remove_all(raw(), eid);
}

int32_t world::count_id(ecs_id_t eid) const {
    return ecs_count_id(raw(), eid);
}

void world::dim(int32_t entity_count) {
    ecs_dim(raw(), entity_count);
}

bool world::progress(float delta_time) {
    return ecs_progress(raw(), delta_time);
}

void world::run_system(const pyflecs::entity& sys, float delta_time) {
    ecs_run(raw(), sys.raw(), delta_time, nullptr);
}

void world::set_pipeline(const pyflecs::entity& pipeline) {
    ecs_set_pipeline(raw(), pipeline.raw());
}

pyflecs::entity world::get_pipeline() const {
    return pyflecs::entity(raw(), ecs_get_pipeline(raw()));
}

void world::set_target_fps(float fps) {
    ecs_set_target_fps(raw(), fps);
}

void world::set_time_scale(float scale) {
    ecs_set_time_scale(raw(), scale);
}

void world::quit() {
    ecs_quit(raw());
}

bool world::should_quit() const {
    return ecs_should_quit(raw());
}

int64_t world::get_tick() const {
    const ecs_world_info_t* wi = ecs_get_world_info(raw());
    return wi ? wi->frame_count_total : 0;
}

float world::delta_time() const {
    const ecs_world_info_t* wi = ecs_get_world_info(raw());
    return wi ? wi->delta_time : 0.0f;
}

const ecs_world_info_t* world::info() const {
    return ecs_get_world_info(raw());
}

void world::emit(ecs_entity_t event, ecs_id_t id, const pyflecs::entity& entity) {
    ecs_event_desc_t desc{};
    desc.event = event;
    desc.ids = nullptr;
    ecs_type_t ids{};
    if (id != 0) {
        ids.array = &id;
        ids.count = 1;
        desc.ids = &ids;
    }
    desc.entity = entity.raw();
    ecs_emit(raw(), &desc);
}

std::string world::to_json() const {
    char* data = ecs_world_to_json(raw(), nullptr);
    if (data == nullptr) {
        return std::string();
    }
    std::string result(data);
    ecs_os_free(data);
    return result;
}

void world::from_json(const std::string& json) {
    const char* res = ecs_world_from_json(raw(), json.c_str(), nullptr);
    if (res == nullptr) {
        throw std::runtime_error("Failed to deserialize world from JSON.");
    }
}
