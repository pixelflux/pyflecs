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

#pragma once

#include "flecs.h"
#include "world_handle.hpp"
#include "entity.hpp"
#include "query.hpp"
#include "iter.hpp"

#include <memory>
#include <string>
#include <vector>

namespace pyflecs {

    class world final {
    public:
        world();
        explicit world(ecs_world_t* stage);
        ~world();

        // Entity creation
        pyflecs::entity entity();
        pyflecs::entity entity(const std::string& name);
        pyflecs::entity entity(const pyflecs::entity& c);
        pyflecs::entity entity_w_id(ecs_id_t eid);
        pyflecs::entity prefab(const std::string& name = "");

        // Lookups
        pyflecs::entity lookup(const std::string& name) const;
        pyflecs::entity lookup_path(const std::string& name) const;
        pyflecs::entity lookup_symbol(const std::string& symbol) const;
        pyflecs::id lookup_by_id(ecs_id_t eid) const;

        // Bulk operations
        std::vector<pyflecs::entity> bulk_entity_w_id(ecs_id_t eid, int32_t count);
        std::vector<ecs_entity_t> bulk_ids_w_id(ecs_id_t eid, int32_t count);
        pyflecs::bulk_entity_builder bulk_entity_builder(int32_t count);

        // Components & tags
        pyflecs::entity component(const std::string& name, size_t size, size_t alignment);
        pyflecs::entity tag(const std::string& name);

        // Queries & iteration
        pyflecs::query create_query(
            const std::string& name,
            const std::string& expr,
            ecs_query_cache_kind_t cache_kind,
            ecs_flags32_t flags,
            const std::vector<ecs_term_t>& terms,
            ecs_id_t group_by = 0);

        pyflecs::iter each_id(ecs_id_t eid);
        pyflecs::iter children(const pyflecs::entity& parent);

        // Staging / Readonly / Deferred execution
        bool readonly_begin(bool multi_threaded = false);
        void readonly_end();
        bool is_readonly() const;
        void merge();
        pyflecs::world get_stage(int32_t stage_id = 0);
        int32_t get_stage_count() const;
        void set_stage_count(int32_t stages);
        bool is_stage() const;

        // Scopes
        pyflecs::entity set_scope(const pyflecs::entity& scope);
        pyflecs::entity get_scope() const;

        // Bulk world operations
        void delete_with(ecs_id_t eid);
        void remove_all(ecs_id_t eid);
        int32_t count_id(ecs_id_t eid) const;
        void dim(int32_t entity_count);

        // Systems & Pipeline / Progress
        bool progress(float delta_time = 0.0f);
        void run_system(const pyflecs::entity& sys, float delta_time = 0.0f);
        void set_pipeline(const pyflecs::entity& pipeline);
        pyflecs::entity get_pipeline() const;
        void set_target_fps(float fps);
        void set_time_scale(float scale);
        void quit();
        bool should_quit() const;
        int64_t get_tick() const;
        float delta_time() const;
        const ecs_world_info_t* info() const;

        // Events
        void emit(ecs_entity_t event, ecs_id_t id, const pyflecs::entity& entity);

        // JSON serialization
        std::string to_json() const;
        void from_json(const std::string& json);

        ecs_world_t* raw() const {
            return mHandle->raw;
        }

        const std::shared_ptr<world_handle>& handle() const {
            return mHandle;
        }

    private:
        std::shared_ptr<world_handle> mHandle;
    };

} // namespace pyflecs
