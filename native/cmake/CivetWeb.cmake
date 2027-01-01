# CivetWeb 1.16's callback is normally invoked only *after* allocating an
# entire frame. Bound that allocation, and notify our handler of read timeouts
# instead of silently retrying them forever. Only modify the build-tree copy.
find_path(CIVETWEB_ROOT src/civetweb.c REQUIRED)
set(civet_source "${CIVETWEB_ROOT}/src/civetweb.c")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${civet_source}")
file(READ "${civet_source}" civet)
function(vox_web_replace before after)
    string(FIND "${civet}" "${before}" found)
    if(found EQUAL -1)
        message(FATAL_ERROR "Expected pinned CivetWeb 1.16, use build_macos.sh --fetch")
    endif()
    string(REPLACE "${before}" "${after}" patched "${civet}")
    set(civet "${patched}" PARENT_SCOPE)
endfunction()
vox_web_replace("/* Allocate space to hold websocket payload */" [=[
    if (data_len > 32000 || !mask_len) {
        if (ws_data_handler) ws_data_handler(conn, -2, NULL, 0, callback_data);
        /* Closing with unread data can reset the socket before the client
         * reads the error and close frames. Only drain a bounded amount,
         * reusing the stack buffer. Never allocate the declared length. */
        shutdown(conn->client.sock, SHUTDOWN_WR);
        for (int tries = 0; tries < 64; ++tries) {
            struct pollfd pending = {conn->client.sock, POLLIN, 0};
            if (poll(&pending, 1, 2) <= 0) break;
            if (recv(conn->client.sock, mem, sizeof(mem), MSG_DONTWAIT) <= 0) break;
        }
        break;
    }
]=])
vox_web_replace("/* TODO: retry condition */" [=[
    if (ws_data_handler) ws_data_handler(conn, -1, NULL, 0, callback_data);
    error = 1;
    break;
]=])
vox_web_replace("/* TODO: get timeout def */" [=[
    if (!ws_data_handler || !ws_data_handler(conn, -1, NULL, 0, callback_data)) break;
]=])
# The synchronous JSON upload handler sends nothing until decoding finishes.
# Check for shutdown or a departed client after its entire body was consumed.
# This helper is local to the pinned, plain HTTP macOS transport.
string(APPEND civet [=[

int vox_http_abandoned(const struct mg_connection *conn) {
    char byte;
    if (!STOP_FLAG_IS_ZERO(&conn->phys_ctx->stop_flag)) return 1;
    ssize_t n = recv(conn->client.sock, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
    return n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
}
]=])
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/vox_http.c" CONTENT "@civet@" @ONLY)
add_library(vox_http STATIC "${CMAKE_CURRENT_BINARY_DIR}/vox_http.c")
target_include_directories(vox_http SYSTEM PUBLIC "${CIVETWEB_ROOT}/include")
target_include_directories(vox_http PRIVATE "${CIVETWEB_ROOT}/src")
target_compile_definitions(vox_http PRIVATE USE_WEBSOCKET NO_SSL NO_CGI NO_FILES NO_CACHING)
