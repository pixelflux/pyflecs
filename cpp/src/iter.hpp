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
#include "entity.hpp"
#include "table.hpp"

#include <cstdint>

namespace pyflecs {

    /**
     * Wraps ecs_iter_t. Can either own an iterator (returned by query::iter()
     * or world::each_id()) or borrow a pointer (inside system/observer callbacks).
     */
    class iter final {
    public:
        explicit iter(ecs_iter_t it);
        explicit iter(ecs_iter_t* borrowed);
        ~iter();

        iter(iter&& other) noexcept;
        iter& operator=(iter&& other) noexcept;
        iter(const iter&) = delete;
        iter& operator=(const iter&) = delete;

        bool next();
        void fini();
        void skip();

        void set_group(uint64_t group_id) {
            ecs_iter_set_group(mpIter, group_id);
        }

        bool changed() {
            return ecs_iter_changed(mpIter);
        }

        int32_t count() const {
            return mpIter->count;
        }

        int32_t offset() const {
            return mpIter->offset;
        }

        const ecs_entity_t* entities_ptr() const {
            return mpIter->entities;
        }

        const ecs_world_t* world_raw() const {
            return mpIter->world;                                   // a stage inside systems; generation_of resolves it
        }

        ecs_entity_t get_entity(size_t idx) const {
            return mpIter->entities[idx];
        }

        int8_t field_count() const {
            return mpIter->field_count;
        }

        size_t field_size(int8_t idx) const {
            return ecs_field_size(mpIter, idx);
        }

        bool field_is_self(int8_t idx) const {
            return ecs_field_is_self(mpIter, idx);
        }

        bool field_is_set(int8_t idx) const {
            return ecs_field_is_set(mpIter, idx);
        }

        bool field_is_readonly(int8_t idx) const {
            return ecs_field_is_readonly(mpIter, idx);
        }

        bool field_is_writeonly(int8_t idx) const {
            return ecs_field_is_writeonly(mpIter, idx);
        }

        ecs_id_t field_id(int8_t idx) const {
            return ecs_field_id(mpIter, idx);
        }

        ecs_entity_t field_src(int8_t idx) const {
            return ecs_field_src(mpIter, idx);
        }

        void* get_field_data(int8_t idx) const;

        bool field_is_sparse(int8_t idx) const {
            return mpIter != nullptr && (mpIter->row_fields & (1llu << idx)) != 0;
        }

        void* get_field_at(int8_t idx, int32_t row) const {
            if (mpIter == nullptr || !ecs_field_is_set(mpIter, idx)) {
                return nullptr;
            }
            size_t sz = ecs_field_size(mpIter, idx);
            if (sz == 0) return nullptr;
            return ecs_field_at_w_size(mpIter, sz, idx, row);
        }

        float delta_time() const {
            return mpIter->delta_time;
        }

        float delta_system_time() const {
            return mpIter->delta_system_time;
        }

        ecs_entity_t event() const {
            return mpIter->event;
        }

        ecs_id_t event_id() const {
            return mpIter->event_id;
        }

        ecs_entity_t system() const {
            return mpIter->system;
        }

        pyflecs::table table() const {
            return pyflecs::table(mpIter->world, mpIter->table);
        }

        ecs_iter_t* raw() {
            return mpIter;
        }

    private:
        ecs_iter_t mOwned{};
        ecs_iter_t* mpIter{nullptr};
        bool mOwning{false};
        bool mFinished{false};
    };

} // namespace pyflecs
