import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { extname } from "node:path";
import { pathToFileURL } from "node:url";

const types = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css",
  ".wasm": "application/wasm", ".json": "application/json" };

// Only serve the static Explorer files, and only over loopback.
export function serve(port = 0) {
  const server = createServer(async (req, res) => {
    const file = req.url.split("?")[0].slice(1) || "index.html";
    const type = types[extname(file)];
    if (!type || !/^[a-z]+\.[a-z]+$/.test(file)) return res.writeHead(404).end();
    try {
      const bytes = await readFile(new URL("../dist/" + file, import.meta.url));
      res.writeHead(200, { "Content-Type": type, "Cache-Control": "no-store" }).end(bytes);
    } catch {
      res.writeHead(404).end("Build first with npm run build");
    }
  });
  return server.listen(port, "127.0.0.1");
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const server = serve(Number(process.env.PORT ?? 4173));
  server.on("listening", () => console.log(`Unfold Explorer · http://127.0.0.1:${server.address().port}/`));
}
