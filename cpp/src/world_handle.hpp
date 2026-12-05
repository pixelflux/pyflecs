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
#include <memory>

namespace pyflecs {

    /**
     * Owns the underlying ecs_world_t* so queries and other handles can safely
     * check liveness via std::weak_ptr before calling cleanup functions.
     */
    struct world_handle final {
        ecs_world_t* raw;
        bool owns;

        world_handle() : raw(ecs_init()), owns(true) {}
        world_handle(ecs_world_t* stage, bool take_ownership)
            : raw(stage), owns(take_ownership) {}

        ~world_handle() {
            if (raw != nullptr && owns) {
                ecs_fini(raw);
                raw = nullptr;
            }
        }

        world_handle(const world_handle&) = delete;
        world_handle& operator=(const world_handle&) = delete;
    };

} // namespace pyflecs
