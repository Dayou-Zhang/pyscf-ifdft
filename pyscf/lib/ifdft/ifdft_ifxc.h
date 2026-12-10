#ifndef IFDFT_IFXC_H
#define IFDFT_IFXC_H
#include <stddef.h>
#if defined(_WIN32) || defined(__CYGWIN__)
# if defined(IFDFT_IFXC_BUILD_DLL)
#  define IFDFT_IFXC_API __declspec(dllexport)
# else
#  define IFDFT_IFXC_API __declspec(dllimport)
# endif
#elif defined(__GNUC__) || defined(__clang__)
# define IFDFT_IFXC_API __attribute__((visibility("default")))
#else
# define IFDFT_IFXC_API
#endif
/* Only this adapter depends on libifxc. Rung3.5/VV10 share the visibility macro. */
#endif
