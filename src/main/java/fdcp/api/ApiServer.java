package fdcp.api;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** JDK 内置 HTTP 服务，无需额外 Web 框架；仅用于本机课程演示。 */
public final class ApiServer implements AutoCloseable {
    private final HttpServer server;
    private final ExecutorService executor;
    private final DemoController demo;
    private final ResultController results;
    private final CountDownLatch stopped = new CountDownLatch(1);

    public ApiServer(int port, DemoController demo, ResultController results) throws IOException {
        this.demo = demo;
        this.results = results;
        this.server = HttpServer.create(new InetSocketAddress("127.0.0.1", port), 0);
        this.executor = Executors.newFixedThreadPool(2);
        server.setExecutor(executor);
        registerJsonRoutes();
        server.createContext("/api/demo/image", this::handleImage);
    }

    private void registerJsonRoutes() {
        server.createContext("/api/health", exchange -> handleJson(exchange,
                () -> "{\"status\":\"UP\",\"mock\":false}"));
        server.createContext("/api/demo/random-episode", exchange -> handlePost(exchange,
                demo::randomEpisode));
        server.createContext("/api/demo/predict", exchange -> handlePost(exchange,
                demo::predict));
        server.createContext("/api/results/summary", exchange -> handleJson(exchange,
                results::summary));
        server.createContext("/api/results/curves", exchange -> handleJson(exchange,
                results::curves));
        server.createContext("/api/results/features", exchange -> handleJson(exchange, () -> {
            Map<String, String> query = query(exchange);
            return results.features(query.get("method"), query.get("stage"));
        }));
    }

    public void start() {
        server.start();
        System.out.println("FDCP API listening on http://127.0.0.1:" + server.getAddress().getPort());
    }

    public void await() throws InterruptedException {
        stopped.await();
    }

    private void handlePost(HttpExchange exchange, BodyHandler handler) throws IOException {
        addCors(exchange);
        if ("OPTIONS".equalsIgnoreCase(exchange.getRequestMethod())) {
            exchange.sendResponseHeaders(204, -1);
            exchange.close();
            return;
        }
        if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
            sendJson(exchange, 405, "{\"error\":\"METHOD_NOT_ALLOWED\"}");
            return;
        }
        handleJson(exchange, () -> handler.handle(
                new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8)));
    }

    private void handleJson(HttpExchange exchange, JsonHandler handler) throws IOException {
        addCors(exchange);
        if ("OPTIONS".equalsIgnoreCase(exchange.getRequestMethod())) {
            exchange.sendResponseHeaders(204, -1);
            exchange.close();
            return;
        }
        try {
            sendJson(exchange, 200, handler.handle());
        } catch (IllegalArgumentException e) {
            sendJson(exchange, 400, error("INVALID_ARGUMENT", e.getMessage()));
        } catch (Exception e) {
            sendJson(exchange, 500, error("INTERNAL_ERROR", e.getMessage()));
        }
    }

    private void handleImage(HttpExchange exchange) throws IOException {
        addCors(exchange);
        try {
            int index = Integer.parseInt(query(exchange).getOrDefault("index", "-1"));
            Path image = demo.imagePath(index);
            byte[] bytes = Files.readAllBytes(image);
            exchange.getResponseHeaders().set("Content-Type", "image/jpeg");
            exchange.getResponseHeaders().set("Cache-Control", "public, max-age=3600");
            exchange.sendResponseHeaders(200, bytes.length);
            exchange.getResponseBody().write(bytes);
        } catch (Exception e) {
            byte[] bytes = error("IMAGE_NOT_FOUND", e.getMessage()).getBytes(StandardCharsets.UTF_8);
            exchange.getResponseHeaders().set("Content-Type", "application/json; charset=utf-8");
            exchange.sendResponseHeaders(404, bytes.length);
            exchange.getResponseBody().write(bytes);
        } finally {
            exchange.close();
        }
    }

    private static void sendJson(HttpExchange exchange, int status, String json) throws IOException {
        byte[] bytes = json.getBytes(StandardCharsets.UTF_8);
        exchange.getResponseHeaders().set("Content-Type", "application/json; charset=utf-8");
        exchange.sendResponseHeaders(status, bytes.length);
        exchange.getResponseBody().write(bytes);
        exchange.close();
    }

    private static void addCors(HttpExchange exchange) {
        exchange.getResponseHeaders().set("Access-Control-Allow-Origin", "*");
        exchange.getResponseHeaders().set("Access-Control-Allow-Headers", "Content-Type");
        exchange.getResponseHeaders().set("Access-Control-Allow-Methods", "GET,POST,OPTIONS");
    }

    private static Map<String, String> query(HttpExchange exchange) {
        Map<String, String> values = new HashMap<>();
        String raw = exchange.getRequestURI().getRawQuery();
        if (raw == null || raw.isBlank()) {
            return values;
        }
        for (String pair : raw.split("&")) {
            String[] parts = pair.split("=", 2);
            values.put(URLDecoder.decode(parts[0], StandardCharsets.UTF_8),
                    parts.length == 2 ? URLDecoder.decode(parts[1], StandardCharsets.UTF_8) : "");
        }
        return values;
    }

    private static String error(String code, String message) {
        String safe = message == null ? "unknown error" : message;
        safe = safe.replace("\\", "\\\\").replace("\"", "\\\"")
                .replace("\r", " ").replace("\n", " ");
        return "{\"error\":\"" + code + "\",\"message\":\"" + safe + "\"}";
    }

    @Override
    public void close() throws Exception {
        server.stop(0);
        executor.shutdownNow();
        demo.close();
        stopped.countDown();
    }

    @FunctionalInterface
    private interface BodyHandler {
        String handle(String body) throws Exception;
    }

    @FunctionalInterface
    private interface JsonHandler {
        String handle() throws Exception;
    }
}
