#include <FLAC/stream_decoder.h>
#include <FLAC/stream_encoder.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <generator>
#include <span>
#include <vector>

#include "algorithm/axis_quantizer.h"
#include "algorithm/dsp_decode.h"
#include "algorithm/plot_waveform.h"
#include "io/interpret_file.h"

// clang-format off
namespace qstorm::io {
void flac_error(const FLAC__StreamDecoder*, FLAC__StreamDecoderErrorStatus, void*) {}

FLAC__StreamDecoderReadStatus flac_read(const FLAC__StreamDecoder*, FLAC__byte buffer[], size_t* bytes, void* client) {
  FlacStream& decoding = *static_cast<FlacStream*>(client);
  const size_t n = std::min(*bytes, decoding.byte.size() - decoding.pos);
  if (n == 0) {
    *bytes = 0;
    return FLAC__STREAM_DECODER_READ_STATUS_END_OF_STREAM;
  }
  std::memcpy(buffer, decoding.byte.data() + decoding.pos, n);
  decoding.pos += n;
  *bytes = n;
  return FLAC__STREAM_DECODER_READ_STATUS_CONTINUE;
}

FLAC__bool flac_eof(const FLAC__StreamDecoder*, void* client) {
  const FlacStream& decoding = *static_cast<const FlacStream*>(client);
  return decoding.pos == decoding.byte.size();
}

FLAC__StreamDecoderWriteStatus flac_decoded(const FLAC__StreamDecoder*, const FLAC__Frame* frame, const FLAC__int32* const buffer[], void* client) {
  FlacStream& decoding = *static_cast<FlacStream*>(client);
  const unsigned nc = frame->header.channels;
  const unsigned n = frame->header.blocksize;
  for (unsigned c = 0; c < nc; ++c) decoding.pending[c].insert(decoding.pending[c].end(), buffer[c], buffer[c] + n);
  return FLAC__STREAM_DECODER_WRITE_STATUS_CONTINUE;
}

void flac_meta(const FLAC__StreamDecoder*, const FLAC__StreamMetadata* m, void* client) {
  FlacStream& decoding = *static_cast<FlacStream*>(client);
  decoding.pending.assign(m->data.stream_info.channels, vec<int32_t>());
  decoding.frame     = m->data.stream_info.total_samples;
  decoding.block     = m->data.stream_info.max_blocksize;
  decoding.hz        = m->data.stream_info.sample_rate / 1000.0;
  decoding.bit_depth = m->data.stream_info.bits_per_sample;
}

FlacStream::FlacStream(std::span<const std::byte> source)
  : byte(source), pos(0), frame(0), block(0), hz(0), bit_depth(0), decoder(FLAC__stream_decoder_new()) {
  FLAC__stream_decoder_init_stream(decoder, flac_read, nullptr, nullptr, nullptr, flac_eof, flac_decoded, flac_meta, flac_error, this);
  FLAC__stream_decoder_process_until_end_of_metadata(decoder);
}

FlacStream::~FlacStream() { FLAC__stream_decoder_delete(decoder); }

vvec<int32_t> FlacStream::read(size_t n) {
  for (vec<int32_t>& plane : pending) plane.reserve(n);
  while (pending.front().size() < n && FLAC__stream_decoder_get_state(decoder) < FLAC__STREAM_DECODER_END_OF_STREAM)
    FLAC__stream_decoder_process_single(decoder);
  vvec<int32_t> taken(pending.size());
  for (size_t c = 0; c < pending.size(); ++c) {
    const size_t m = std::min(n, pending[c].size());
    if (m == pending[c].size()) taken[c].swap(pending[c]);
    else {
      taken[c].assign(pending[c].begin(), pending[c].begin() + static_cast<std::ptrdiff_t>(m));
      pending[c].erase(pending[c].begin(), pending[c].begin() + static_cast<std::ptrdiff_t>(m));
    }
  }
  return taken;
}

FLAC__StreamEncoderWriteStatus flac_encoded(const FLAC__StreamEncoder*, const FLAC__byte buffer[], size_t bytes, uint32_t, uint32_t, void* client) {
  vec<std::byte>& encoded = *static_cast<vec<std::byte>*>(client);
  const std::byte* p = reinterpret_cast<const std::byte*>(buffer);
  encoded.insert(encoded.end(), p, p + bytes);
  return FLAC__STREAM_ENCODER_WRITE_STATUS_OK;
}

Pcm flac_decode(std::span<const std::byte> bytes, double x0, const Qtz& qz) {
  FlacStream stream(bytes);
  const vvec<int32_t> plane = stream.read(stream.frame);
  const Qtz qx{plane.front().size(), stream.hz, x0};
  return Pcm{plane, qx, stream.bit_depth, db::wave, qz};
}

namespace {
std::generator<Pcm> pcm_frame(std::span<const std::byte> audio, int bits) {
  FlacStream stream(audio);
  const size_t chunk = std::bit_ceil(stream.block);
  const Qtz nyquist = Qtz::nyquist(stream.hz);
  for (size_t i0 = 0; i0 < stream.frame; i0 += chunk) {
    const vvec<int32_t> plane = stream.read(chunk);
    const Qtz chunk_x{plane.front().size(), stream.hz, 0.0};
    co_yield Pcm{plane, chunk_x, bits, db::wave, nyquist};
  }
}

Pcm pcm_probe(const FlacStream& stream, int bits) {
  const size_t nc = stream.pending.size();
  const Qtz nyquist = Qtz::nyquist(stream.hz);
  return Pcm{vvec<int32_t>(nc, vec<int32_t>(1)), Qtz{1, stream.hz, 0.0}, bits, db::wave, nyquist};
}

std::generator<Spectrum<>> ch_mean_chunk(std::span<const std::byte> audio, int bits, double z1, db::Scale mix) {
  std::generator<Spectrum<>> sample = sample_chunk(audio, bits, z1);
  auto each = sample.begin();
  const Spectrum<>& first = *each;
  co_yield Spectrum<>::shape(first.x_axis(), first.bit_depth(), first.scale(), first.z_axis(), 1, ch::mono);
  for (++each; each != sample.end(); ++each) co_yield (*each).as(ch::mono, mix);
}
}

std::generator<Spectrum<>> sample_chunk(std::span<const std::byte> audio, int bits, double z1) {
  const FlacStream stream(audio);
  const Qtz qx{stream.frame, stream.hz, 0.0};
  const Qtz qz{1, 1.0 / z1, 0.0};
  co_yield Spectrum<>::shape(qx, bits, db::log, qz, stream.pending.size());

  double top = 0.0;
  for (const Pcm& pcm : pcm_frame(audio, bits))
    for (size_t c = 0; c < pcm.n_ch(); ++c)
      for (const int32_t sample : pcm.span(c)) top = std::max<double>(top, std::abs(sample));

  for (const Pcm& pcm : pcm_frame(audio, bits))
    co_yield algorithm::sample_level(pcm, top, z1);
}

std::generator<Spectrum<>> log_mono_chunk(std::span<const std::byte> audio, int bits, double z1) { return ch_mean_chunk(audio, bits, z1, db::log); }
std::generator<Spectrum<>> lin_mono_chunk(std::span<const std::byte> audio, int bits, double z1) { return ch_mean_chunk(audio, bits, z1, db::pow); }

std::generator<vec<Level>> level_chunk(std::span<const std::byte> audio, int bits) {
  const FlacStream stream(audio);
  const size_t nc = stream.pending.size();
  const size_t chunk = std::bit_ceil(stream.block);
  vec<Qtz> level_x{Qtz{stream.frame, stream.hz, 0.0}};
  while (level_x.back().n > 1) level_x.push_back(algorithm::pair_axis(level_x.back()));
  const size_t top_level = std::min(level_x.size(), static_cast<size_t>(std::countr_zero(chunk)) + 1);

  const Level lane_probe = algorithm::waveform_pyramid(pcm_probe(stream, bits), 1).front();
  const size_t rows = lane_probe.n_ch();
  vec<Level> shape;
  for (const Qtz& each_x : level_x)
    shape.push_back(Level::shape(each_x, bits, db::wave, lane_probe.z_axis(), rows, ch::plane));
  co_yield shape;

  vvec<float> top(rows);
  for (const Pcm& pcm : pcm_frame(audio, bits)) {
    vec<Level> level = algorithm::waveform_pyramid(pcm, top_level);
    level.resize(top_level);
    for (size_t r = 0; r < rows; ++r) top[r].push_back(level[top_level - 1].span(r).front());
    co_yield level;
  }

  Level lane{top, level_x[top_level - 1], bits, db::wave, lane_probe.z_axis(), ch::plane};
  vec<Level> tail(level_x.size());
  for (size_t l = top_level; l < level_x.size(); ++l) {
    lane = algorithm::pair_peak(lane, rows / nc);
    tail[l] = lane;
  }
  co_yield tail;
}

template std::expected<vec<std::byte>, std::string> flac_encode(const Pcm&, int);
template std::expected<vec<std::byte>, std::string> flac_encode(const Spectrum<>&, int);
template std::expected<void, std::string> flac_write(const std::filesystem::path&, const Pcm&, int);
template std::expected<void, std::string> flac_write(const std::filesystem::path&, const Spectrum<>&, int);

template <typename Y>
std::expected<vec<std::byte>, std::string> flac_encode(const Spectrum<Y>& spc, int bit_depth) {
  const int depth = bit_depth > 0 ? bit_depth : spc.bit_depth();
  const Pcm pcm   = [&]() {
    if constexpr (std::is_same_v<Y, int32_t>)
      return depth == spc.bit_depth() ? spc : spc.template as<int32_t>(db::wave, depth);
    else
      return spc.template as<int32_t>(db::wave, depth);
  }();

  vec<std::byte> encoded;
  const size_t nc = pcm.n_ch();
  vec<const FLAC__int32*> buffer;
  for (size_t c = 0; c < nc; ++c) buffer.push_back(pcm.span(c).data());
  FLAC__StreamEncoder* encoder = FLAC__stream_encoder_new();
  FLAC__stream_encoder_set_channels(encoder, static_cast<uint32_t>(nc));
  FLAC__stream_encoder_set_bits_per_sample(encoder, static_cast<uint32_t>(depth));
  FLAC__stream_encoder_set_sample_rate(encoder, static_cast<uint32_t>(std::lround(pcm.x_axis().rho * 1000.0)));
  FLAC__stream_encoder_set_total_samples_estimate(encoder, pcm.size());
  FLAC__stream_encoder_init_stream(encoder, flac_encoded, nullptr, nullptr, nullptr, &encoded);
  const bool processed = FLAC__stream_encoder_process(encoder, buffer.data(), static_cast<uint32_t>(pcm.size()));
  const std::string state = FLAC__stream_encoder_get_resolved_state_string(encoder);
  const bool finished = FLAC__stream_encoder_finish(encoder);
  FLAC__stream_encoder_delete(encoder);
  if (!processed || !finished) return std::unexpected(state);
  return encoded;
}

template <typename Y>
std::expected<void, std::string> flac_write(const std::filesystem::path& path, const Spectrum<Y>& spc, int bit_depth) {
  const std::expected<vec<std::byte>, std::string> bytes = flac_encode(spc, bit_depth);
  if (!bytes) return std::unexpected(bytes.error());
  if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (fd < 0) return std::unexpected("failed to open " + path.string());
  const std::byte* at  = bytes->data();
  size_t           rem = bytes->size();
  while (rem > 0) {
    const ssize_t n = ::write(fd, at, rem);
    if (n <= 0) {
      ::close(fd);
      return std::unexpected("failed to write " + path.string());
    }
    at += n;
    rem -= n;
  }
  ::close(fd);
  return {};
}

vec<std::byte> span_flac(const Pcm& pcm, double x0, double x1, int bit_depth) {
  const Pcm part = pcm[ms{x0}, ms{std::min<double>(x1, pcm.x1())}];
  return flac_encode(part, bit_depth).value();
}
}
