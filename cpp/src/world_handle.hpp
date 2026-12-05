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
#include <cstdint>
#include <memory>
#include <unordered_map>

namespace pyflecs {

    /**
     * Structural generation of each world: incremented whenever an entity gains or loses a component, tag or pair
     * (which includes creation into a table and deletion).  Those are exactly the changes that can move rows between
     * tables or reallocate table columns, so a NumPy view into table memory is valid only while the generation it
     * was created at is current.
     */
    inline std::unordered_map<const ecs_world_t*, uint64_t*>& generation_registry() {
        static std::unordered_map<const ecs_world_t*, uint64_t*> reg;
        return reg;
    }

    /** Generation of the world owning ``w`` (``w`` may be a stage).  Unknown pointers (a destroyed world) are never
     * dereferenced and give UINT64_MAX, which no view was created at, so their views read as stale. */
    inline uint64_t generation_of(const ecs_world_t* w) {
        auto& reg = generation_registry();
        auto found = reg.find(w);
        if (found != reg.end()) return *found->second;
        for (auto& entry : reg) {                                    // a stage of a live world
            ecs_world_t* real = const_cast<ecs_world_t*>(entry.first);
            int32_t n = ecs_get_stage_count(real);
            for (int32_t i = 0; i < n; ++i) {
                if (ecs_get_stage(real, i) == w) return *entry.second;
            }
        }
        return UINT64_MAX;
    }

    inline void bump_generation(ecs_iter_t* it) {
        // DontFragment ids live outside the tables: adding or removing them moves no rows, so views stay valid
        ecs_world_t* w = it->world;
        ecs_id_t id = it->event_id;
        ecs_entity_t c = ECS_IS_PAIR(id) ? ecs_pair_first(w, id) : id;
        if (c != 0 && ecs_is_alive(w, c) && ecs_has_id(w, c, EcsDontFragment)) {
            return;
        }
        ++*static_cast<uint64_t*>(it->ctx);
    }

    /**
     * Owns the underlying ecs_world_t* so queries and other handles can safely
     * check liveness via std::weak_ptr before calling cleanup functions.
     */
    struct world_handle final {
        ecs_world_t* raw;
        bool owns;
        uint64_t generation = 1;

        world_handle() : raw(ecs_init()), owns(true) { watch_structure(); }
        world_handle(ecs_world_t* stage, bool take_ownership)
            : raw(stage), owns(take_ownership) {}

        ~world_handle() {
            if (raw != nullptr && owns) {
                generation_registry().erase(raw);
                ecs_fini(raw);
                raw = nullptr;
            }
        }

        /** Two C observers (``*`` and ``(*, *)``, OnAdd and OnRemove) bump ``generation``; no Python involved. */
        void watch_structure() {
            generation_registry()[raw] = &generation;
            const ecs_id_t ids[2] = {EcsWildcard, ecs_pair(EcsWildcard, EcsWildcard)};
            for (ecs_id_t id : ids) {
                ecs_observer_desc_t desc{};
                desc.query.terms[0].id = id;
                desc.events[0] = EcsOnAdd;
                desc.events[1] = EcsOnRemove;
                desc.callback = bump_generation;
                desc.ctx = &generation;
                ecs_observer_init(raw, &desc);
            }
        }

        world_handle(const world_handle&) = delete;
        world_handle& operator=(const world_handle&) = delete;
    };

} // namespace pyflecs
