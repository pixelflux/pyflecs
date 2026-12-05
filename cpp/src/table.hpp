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

#include <string>

namespace pyflecs {

    /**
     * Wraps an ecs_table_t* for direct archetype/column inspection and zero-copy
     * column access.
     */
    class table final {
    public:
        table(ecs_world_t* world, ecs_table_t* tbl)
            : mpWorld(world), mpRaw(tbl) {}

        bool is_valid() const {
            return mpRaw != nullptr;
        }

        int32_t count() const {
            if (!mpRaw) return 0;
            return ecs_table_count(mpRaw);
        }

        pyflecs::type type() const {
            if (!mpRaw) return pyflecs::type(mpWorld, nullptr);
            return pyflecs::type(mpWorld, ecs_table_get_type(mpRaw));
        }

        bool has_id(ecs_id_t eid) const {
            if (!mpRaw) return false;
            return ecs_table_has_id(mpWorld, mpRaw, eid);
        }

        int32_t get_column_index(ecs_id_t eid) const {
            if (!mpRaw) return -1;
            return ecs_table_get_column_index(mpWorld, mpRaw, eid);
        }

        void* get_column_data(ecs_id_t eid) const {
            if (!mpRaw) return nullptr;
            return ecs_table_get_id(mpWorld, mpRaw, eid, 0);
        }

        std::string str() const {
            if (!mpRaw) return std::string();
            char* data = ecs_table_str(mpWorld, mpRaw);
            if (!data) return std::string();
            std::string result(data);
            ecs_os_free(data);
            return result;
        }

        ecs_table_t* raw() const {
            return mpRaw;
        }

        ecs_world_t* world_raw() const {
            return mpWorld;
        }

    private:
        ecs_world_t* mpWorld;
        ecs_table_t* mpRaw;
    };

} // namespace pyflecs
