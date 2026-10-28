#pragma once
#include <cstdarg>
#include <cstdio>
#include <string>

namespace vosr {

// Fatal engine failure. The diagnostic is printed to stderr exactly as the tool always printed it,
// then the failure unwinds as an exception instead of aborting the process: the command line tool
// turns it into its nonzero exit, and an in-process library caller (src/vosr_lib.h) receives the
// same text as a status while the host keeps running.
struct Error {
    std::string message;
};

[[noreturn]] inline void fail(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    char buffer[1024];
    vsnprintf(buffer, sizeof(buffer), fmt, ap);
    va_end(ap);
    fputs(buffer, stderr);
    throw Error{std::string(buffer)};
}

} // namespace vosr
