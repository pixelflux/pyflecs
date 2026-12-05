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
#include "iter.hpp"

#include <memory>
#include <stdexcept>
#include <string>

namespace pyflecs {

    class query final {
    public:
        query(std::weak_ptr<world_handle> handle, ecs_query_t* q);
        ~query();

        query(query&& other) noexcept;
        query& operator=(query&& other) noexcept;
        query(const query&) = delete;
        query& operator=(const query&) = delete;

        pyflecs::iter iter() const;

        int8_t term_count() const {
            return mpRaw->term_count;
        }

        int8_t field_count() const {
            return mpRaw->field_count;
        }

        ecs_term_t term(int8_t idx) const {
            if (idx < 0 || idx >= mpRaw->term_count) {
                throw std::out_of_range("Term index out of range.");
            }
            return mpRaw->terms[idx];
        }

        ecs_query_count_t count() const {
            return ecs_query_count(mpRaw);
        }

        bool is_true() const {
            return ecs_query_is_true(mpRaw);
        }

        bool changed() const {
            return ecs_query_changed(mpRaw);
        }

        std::string str() const {
            char* s = ecs_query_str(mpRaw);
            if (!s) return std::string();
            std::string result(s);
            ecs_os_free(s);
            return result;
        }

        std::string plan() const {
            char* s = ecs_query_plan(mpRaw);
            if (!s) return std::string();
            std::string result(s);
            ecs_os_free(s);
            return result;
        }

        ecs_query_t* raw() const {
            return mpRaw;
        }

    private:
        std::weak_ptr<world_handle> mHandle;
        ecs_query_t* mpRaw{nullptr};
    };

} // namespace pyflecs
