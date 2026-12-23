#pragma once

/**
 * @brief Runtime mode support macros
 *
 * When RT_RUNTIME is defined, enables virtual functions and dynamic dispatch
 * for hot-reload support. When not defined, provides zero-overhead static linking.
 */

#ifdef RT_RUNTIME

#define RT_DECL
#define rt_virtual virtual

#else

#define RT_DECL
#define rt_virtual

#endif
