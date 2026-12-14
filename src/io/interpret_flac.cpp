#include <FLAC/stream_decoder.h>
#include <FLAC/stream_encoder.h>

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
#include "algorithm/axis_signal.h"
#include "io/interpret_file.h"
#include "io/plot_waveform.h"

// clang-format off
namespace qstorm::io {
void flac_error(const FLAC__StreamDecoder*, FLAC__StreamDecoderErrorStatus, void*) {}

FLAC__StreamDecoderReadStatus flac_read(const FLAC__StreamDecoder*, FLAC__byte buffer[], std::size_t* bytes, void* client) {
  FlacStream& decoding = *static_cast<FlacStream*>(client);
  const std::size_t n = std::min(*bytes, decoding.byte.size() - decoding.pos);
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

vvec<int32_t> FlacStream::read(std::size_t n) {
  for (vec<int32_t>& plane : pending) plane.reserve(n);
  while (pending.front().size() < n && FLAC__stream_decoder_get_state(decoder) < FLAC__STREAM_DECODER_END_OF_STREAM) FLAC__stream_decoder_process_single(decoder);
  vvec<int32_t> taken(pending.size());
  for (std::size_t c = 0; c < pending.size(); ++c) {
    const std::size_t m = std::min(n, pending[c].size());
    if (m == pending[c].size()) taken[c].swap(pending[c]);
    else {
      const std::ptrdiff_t dm = m;
      taken[c].assign(pending[c].begin(), pending[c].begin() + dm);
      pending[c].erase(pending[c].begin(), pending[c].begin() + dm);
    }
  }
  return taken;
}

FLAC__StreamEncoderWriteStatus flac_encoded(const FLAC__StreamEncoder*, const FLAC__byte buffer[], std::size_t bytes, uint32_t, uint32_t, void* client) {
  vec<std::byte>& encoded = *static_cast<vec<std::byte>*>(client);
  const std::span<const std::byte> raw = std::as_bytes(std::span<const FLAC__byte>(buffer, bytes));
  encoded.insert(encoded.end(), raw.begin(), raw.end());
  return FLAC__STREAM_ENCODER_WRITE_STATUS_OK;
}

Pcm flac_decode(std::span<const std::byte> bytes, double x0) {
  FlacStream stream(bytes);
  const vvec<int32_t> plane = stream.read(stream.frame);
  const Qtz qx{plane.front().size(), stream.hz, x0};
  return Pcm{plane, qx, stream.bit_depth, db::wave};
}

namespace {
Signal<> sample_level(const Pcm& pcm, double input) {
  const std::size_t nc = pcm.n_ch();
  Signal<> sample{pcm.x_axis(), pcm.bit_depth(), db::log, nc, pcm.layout()};
  for (std::size_t c = 0; c < nc; ++c) {
    const std::span<const std::int32_t> amp = pcm.span(c);
    Signal<>                            ch  = sample.channel(c);
    std::size_t                         i   = 0;
    for (auto [x, y] : ch) {
      (void)x;
      y = db{amp[i++] / input, db::lin};
    }
  }
  return sample;
}

std::generator<Pcm> pcm_frame(std::span<const std::byte> audio, int bits) {
  FlacStream stream(audio);
  const std::size_t chunk = std::bit_ceil(stream.block);
  for (std::size_t i0 = 0; i0 < stream.frame; i0 += chunk) {
    const vvec<int32_t> plane = stream.read(chunk);
    const Qtz chunk_x{plane.front().size(), stream.hz, 0.0};
    co_yield Pcm{plane, chunk_x, bits, db::wave};
  }
}

Pcm pcm_probe(const FlacStream& stream, int bits) {
  const std::size_t nc = stream.pending.size();
  return Pcm{vvec<int32_t>(nc, vec<std::int32_t>(1)), Qtz{1, stream.hz, 0.0}, bits, db::wave};
}

std::generator<Signal<>> ch_mean_chunk(std::span<const std::byte> audio, int bits, db::Scale mix) {
  std::generator<Signal<>> sample = sample_chunk(audio, bits);
  auto each = sample.begin();
  const Signal<>& first = *each;
  co_yield Signal<>::shape(first.x_axis(), first.bit_depth(), first.scale(), 1, ch::mono);
  for (++each; each != sample.end(); ++each) co_yield (*each).as(ch::mono, mix);
}
}

std::generator<Signal<>> sample_chunk(std::span<const std::byte> audio, int bits) {
  const FlacStream stream(audio);
  const Qtz qx{stream.frame, stream.hz, 0.0};
  co_yield Signal<>::shape(qx, bits, db::log, stream.pending.size());
  double top = 0.0;
  for (const Pcm& pcm : pcm_frame(audio, bits)) for (std::size_t c = 0; c < pcm.n_ch(); ++c) for (const int32_t sample : pcm.span(c)) top = std::max<double>(top, std::abs(sample));
  for (const Pcm& pcm : pcm_frame(audio, bits)) co_yield sample_level(pcm, top);
}

std::generator<Signal<>> log_mono_chunk(std::span<const std::byte> audio, int bits) { return ch_mean_chunk(audio, bits, db::log); }
std::generator<Signal<>> lin_mono_chunk(std::span<const std::byte> audio, int bits) { return ch_mean_chunk(audio, bits, db::pow); }

std::generator<vec<Level>> level_chunk(std::span<const std::byte> audio, int bits) {
  const FlacStream stream(audio);
  const std::size_t nc = stream.pending.size();
  const std::size_t chunk = std::bit_ceil(stream.block);
  vec<Qtz> level_x{Qtz{stream.frame, stream.hz, 0.0}};
  while (level_x.back().n > 1) level_x.push_back(io::pair_axis(level_x.back()));
  const std::size_t n_shift   = std::countr_zero(chunk);
  const std::size_t top_level = std::min(level_x.size(), n_shift + 1);
  const Level lane_probe = io::waveform_pyramid(pcm_probe(stream, bits), 1).front();
  const std::size_t rows = lane_probe.n_ch();
  vec<Level> shape;
  for (const Qtz& each_x : level_x) shape.push_back(Level::shape(each_x, bits, db::wave, rows, ch::plane));
  co_yield shape;

  vvec<float> top(rows);
  for (const Pcm& pcm : pcm_frame(audio, bits)) {
    vec<Level> level = io::waveform_pyramid(pcm, top_level);
    level.resize(top_level);
    for (std::size_t r = 0; r < rows; ++r) top[r].push_back(level[top_level - 1].span(r).front());
    co_yield level;
  }

  Level lane{top, level_x[top_level - 1], bits, db::wave, ch::plane};
  vec<Level> tail(level_x.size());
  for (std::size_t l = top_level; l < level_x.size(); ++l) {
    lane = io::pair_peak(lane, rows / nc);
    tail[l] = lane;
  }
  co_yield tail;
}

template std::expected<vec<std::byte>, std::string> flac_encode(const Pcm&, int);
template std::expected<vec<std::byte>, std::string> flac_encode(const Signal<>&, int);
template std::expected<void, std::string> flac_write(const std::filesystem::path&, const Pcm&, int);
template std::expected<void, std::string> flac_write(const std::filesystem::path&, const Signal<>&, int);

namespace {
template <typename Y>
Pcm to_pcm(const Signal<Y>& spc, int depth) {
  if constexpr (std::is_same_v<Y, int32_t>)  return depth == spc.bit_depth() ? spc : spc.template as<int32_t>(db::wave, depth);
  else return spc.template as<int32_t>(db::wave, depth);
}
}

template <typename Y>
std::expected<vec<std::byte>, std::string> flac_encode(const Signal<Y>& spc, int bit_depth) {
  const int depth = bit_depth > 0 ? bit_depth : spc.bit_depth();
  const Pcm pcm   = to_pcm(spc, depth);

  vec<std::byte> encoded;
  const std::size_t nc = pcm.n_ch();
  vec<const FLAC__int32*> buffer;
  for (std::size_t c = 0; c < nc; ++c) buffer.push_back(pcm.span(c).data());
  FLAC__StreamEncoder* encoder = FLAC__stream_encoder_new();
  const std::uint32_t ch_n  = nc;
  const std::uint32_t bps   = depth;
  const std::uint32_t sr_hz = std::lround(pcm.x_axis().rho * 1000.0);
  const std::uint32_t n_sm  = pcm.size();
  FLAC__stream_encoder_set_channels(encoder, ch_n);
  FLAC__stream_encoder_set_bits_per_sample(encoder, bps);
  FLAC__stream_encoder_set_sample_rate(encoder, sr_hz);
  FLAC__stream_encoder_set_total_samples_estimate(encoder, pcm.size());
  FLAC__stream_encoder_init_stream(encoder, flac_encoded, nullptr, nullptr, nullptr, &encoded);
  const bool processed = FLAC__stream_encoder_process(encoder, buffer.data(), n_sm);
  const std::string state = FLAC__stream_encoder_get_resolved_state_string(encoder);
  const bool finished = FLAC__stream_encoder_finish(encoder);
  FLAC__stream_encoder_delete(encoder);
  if (!processed || !finished) return std::unexpected(state);
  return encoded;
}

template <typename Y>
std::expected<void, std::string> flac_write(const std::filesystem::path& path, const Signal<Y>& spc, int bit_depth) {
  const std::expected<vec<std::byte>, std::string> bytes = flac_encode(spc, bit_depth);
  if (!bytes) return std::unexpected(bytes.error());
  if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
  File file;
  if (!file.create(path))  return std::unexpected(path.string());
  if (!file.write(*bytes)) return std::unexpected(path.string());
  return {};
}

vec<std::byte> span_flac(const Pcm& pcm, double x0, double x1, int bit_depth) {
  const Pcm part = pcm[ms{x0}, ms{std::min<double>(x1, pcm.x1())}];
  return flac_encode(part, bit_depth).value();
}
}
