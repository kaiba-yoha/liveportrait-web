const RELEASE_BASE = 'https://github.com/kaiba-yoha/liveportrait-web/releases/download/v1.0.0-models';
const VALID = new Set([
  'appearance_feature_extractor.onnx',
  'motion_extractor.onnx',
  'warping_module.onnx',
  'spade_generator.onnx',
]);

export async function onRequest({ params }) {
  const model = params.model;
  if (!VALID.has(model)) {
    return new Response('Not found', { status: 404 });
  }

  const upstream = await fetch(`${RELEASE_BASE}/${model}`, {
    redirect: 'follow',
    headers: { 'User-Agent': 'CloudflarePages/1.0' },
  });

  if (!upstream.ok) {
    return new Response('Upstream error', { status: 502 });
  }

  // Stream upstream body with CORS headers added
  return new Response(upstream.body, {
    status: 200,
    headers: {
      'Content-Type': 'application/octet-stream',
      'Content-Length': upstream.headers.get('Content-Length') || '',
      'Access-Control-Allow-Origin': '*',
      'Cache-Control': 'public, max-age=86400, immutable',
    },
  });
}
