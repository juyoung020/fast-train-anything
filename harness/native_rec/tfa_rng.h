/* tfa_rng.h - force-included into every translation unit of a recorded C/C++ reference
 * (`-include tfa_rng.h`, set by tfa_record.cmake). Routes every random draw through the recorder
 * runtime, which records it (record mode) or replaces it with a recorded draw (inject mode).
 *
 * Covered: C `rand()`, and the raw output of the standard <random> engines minstd_rand0
 * (= libstdc++ std::default_random_engine), minstd_rand, mt19937, mt19937_64. Distributions are
 * deterministic functions of engine outputs, so injecting engine outputs reproduces every
 * distribution draw (normal_distribution's cached second value included).
 * Not covered (the recorder reports them when the replay differs): std::random_device, ranlux,
 * knuth_b, custom engines, rand_r/drand48, reading /dev/urandom.
 */
#ifndef TFA_RNG_H
#define TFA_RNG_H
/* sources that define _CRT_RAND_S before <stdlib.h> (expat) still get rand_s although we include it first */
#if defined(_WIN32) && !defined(_CRT_RAND_S)
#define _CRT_RAND_S
#endif
#ifdef __cplusplus
extern "C" {
#endif
/* kind: 0 rand, 1 minstd_rand0, 2 minstd_rand, 3 mt19937, 4 mt19937_64 */
unsigned long long tfa_rng_draw(int kind, unsigned long long value) __attribute__((no_instrument_function));
int tfa_rand(void) __attribute__((no_instrument_function));
#ifdef __cplusplus
}
#endif

#include <stdlib.h>
#ifdef __cplusplus
#include <cstdlib>
namespace std { using ::tfa_rand; }
#include <random>

#define TFA_MT_BODY                                         \
    if (_M_p >= state_size) _M_gen_rand();                  \
    result_type __z = _M_x[_M_p++];                         \
    __z ^= (__z >> tempering_u) & tempering_d;                              \
    __z ^= (__z << tempering_s) & tempering_b;                              \
    __z ^= (__z << tempering_t) & tempering_c;                              \
    __z ^= (__z >> tempering_l);

template <> inline __attribute__((no_instrument_function)) std::minstd_rand0::result_type std::minstd_rand0::operator()() {
    _M_x = std::__detail::__mod<result_type, 16807UL, 0UL, 2147483647UL>(_M_x);
    _M_x = (result_type)tfa_rng_draw(1, _M_x);
    return _M_x;
}
template <> inline __attribute__((no_instrument_function)) std::minstd_rand::result_type std::minstd_rand::operator()() {
    _M_x = std::__detail::__mod<result_type, 48271UL, 0UL, 2147483647UL>(_M_x);
    _M_x = (result_type)tfa_rng_draw(2, _M_x);
    return _M_x;
}
template <> inline __attribute__((no_instrument_function)) std::mt19937::result_type std::mt19937::operator()() {
    TFA_MT_BODY
    return (result_type)tfa_rng_draw(3, __z);
}
template <> inline __attribute__((no_instrument_function)) std::mt19937_64::result_type std::mt19937_64::operator()() {
    TFA_MT_BODY
    return (result_type)tfa_rng_draw(4, __z);
}
#undef TFA_MT_BODY
#endif /* __cplusplus */

#define rand() tfa_rand()
#endif /* TFA_RNG_H */
