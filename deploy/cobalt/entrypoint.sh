#!/bin/sh
set -eu

node --input-type=module -e 'import fs from "node:fs"; const key = process.env.COBALT_API_KEY; if (!key) throw new Error("COBALT_API_KEY is required"); fs.writeFileSync("/tmp/keys.json", JSON.stringify({ [key]: { name: "voxa-vision", limit: 120, allowedServices: "all" } }));'

node /app/src/cobalt &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT INT TERM

node --input-type=module <<'NODE'
const base = "http://127.0.0.1:10000/";
const key = process.env.COBALT_API_KEY;
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
let ready = false;

for (let i = 0; i < 30; i++) {
  try {
    const response = await fetch(base);
    if (response.ok) { ready = true; break; }
  } catch {}
  await sleep(1000);
}

if (!ready) {
  console.log("COBALT_AUTH_SELFTEST unavailable: local API did not become ready");
} else {
  const headers = { "Accept": "application/json", "Content-Type": "application/json" };
  const body = JSON.stringify({ url: "not-a-valid-url" });
  const request = async (authorization) => {
    const h = { ...headers };
    if (authorization) h.Authorization = authorization;
    const response = await fetch(base, { method: "POST", headers: h, body });
    let data = {};
    try { data = await response.json(); } catch {}
    return { status: response.status, code: data?.error?.code ?? data?.code ?? "none" };
  };

  try {
    const anonymous = await request(null);
    const authenticated = await request("Api-Key " + key);
    const pass = anonymous.code === "error.api.auth.key.missing" &&
      authenticated.code === "error.api.invalid_body";
    console.log("COBALT_AUTH_SELFTEST " + (pass ? "PASS" : "CHECK") +
      " anonymous_status=" + anonymous.status +
      " anonymous_code=" + anonymous.code +
      " keyed_status=" + authenticated.status +
      " keyed_code=" + authenticated.code);
  } catch (error) {
    console.log("COBALT_AUTH_SELFTEST ERROR " + String(error?.message ?? error));
  }
}
NODE

wait "$server_pid"
