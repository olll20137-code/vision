#!/bin/sh
set -eu
node --input-type=module -e 'import fs from "node:fs"; const key = process.env.COBALT_API_KEY; if (!key) throw new Error("COBALT_API_KEY is required"); fs.writeFileSync("/app/keys.json", JSON.stringify({ [key]: { name: "voxa-vision", limit: 120, allowedServices: "all" } }));'
exec node /app/src/cobalt
