/* fta_zone.h — host zone API of fta-instr (link fta_instr.dll / libfta_instr.so).
 *   FTA_ZONE_BEGIN(my_zone, "name");  ...  FTA_ZONE_END();
 * C++: { FTA_ZONE("name"); ... }   (RAII)
 * Recording starts when $FTA_ZONE_OUT is set (fta-prof run sets it) or after fta_zone_start(path).
 */
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct fta_zone_loc { const char* name; const char* file; uint32_t line; } fta_zone_loc;
void fta_zone_begin(const fta_zone_loc* loc);
void fta_zone_end(void);
void fta_zone_flush(void);
int fta_zone_start(const char* path);
#ifdef __cplusplus
}
struct FtaZoneScope { explicit FtaZoneScope(const fta_zone_loc* l) { fta_zone_begin(l); } ~FtaZoneScope() { fta_zone_end(); } };
#define FTA_ZONE_CAT2(a, b) a##b
#define FTA_ZONE_CAT(a, b) FTA_ZONE_CAT2(a, b)
#define FTA_ZONE(name) static const fta_zone_loc FTA_ZONE_CAT(fta_loc_, __LINE__) = { name, __FILE__, __LINE__ }; FtaZoneScope FTA_ZONE_CAT(fta_scope_, __LINE__)(&FTA_ZONE_CAT(fta_loc_, __LINE__))
#endif
#define FTA_ZONE_BEGIN(var, name) static const fta_zone_loc var = { name, __FILE__, __LINE__ }; fta_zone_begin(&var)
#define FTA_ZONE_END() fta_zone_end()
