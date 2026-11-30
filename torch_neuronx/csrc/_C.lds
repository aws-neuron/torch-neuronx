/* Version script for _C.so.
 *
 * _C.so links protobuf and abseil statically. Keep them out of the dynamic
 * symbol table. Another library in the process (for example the libprotobuf of
 * NIXL) can then use its own copy. The dynamic linker merges STB_GNU_UNIQUE
 * symbols of the same name across the process, also for RTLD_LOCAL loads, so
 * an exported copy makes two protobuf versions share one object.
 *
 * The patterns match the mangled name of every symbol that contains a type or
 * function of the google::protobuf or absl namespaces, plus the unmangled
 * symbols of abseil, of the protobuf descriptor tables and of the protobuf
 * utf8_range library. Every other symbol keeps its default visibility.
 */
{
  global:
    *;
  local:
    *6google8protobuf*;
    *4absl*;
    Absl*;
    descriptor_table_google_*;
    utf8_range_*;
};
