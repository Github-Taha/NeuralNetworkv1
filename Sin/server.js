// server.js
// Trains the network and streams progress to the browser with Server-Sent Events.
// Run with: node server.js

const http = require("http");
const fs = require("fs");
const path = require("path");
const { NeuralNetwork3 } = require("./network");

const PORT = 3005;
const MODEL_NAME = "SineNet-A";
const X_RANGE = 5;             // learn sin(x) for x in [-5, 5]
const CURVE_POINTS = 300;      // resolution of the model curve sent to the browser
const TARGET_SCALE = 2;        // targets are (y+1)/2, so an error e in target space is 2e in y space
const STUCK_RANGE = 1e-4;      // a unit whose activation varies less than this is "stuck"
const TREND_WINDOW = 10;       // snapshots used for the improvement stat

const NETWORK_CONFIG = {
    inputCount: 1,
    hiddenCounts: [10, 15, 10],
    outputCount: 1,
    hiddenActivation: "relu",
    outputActivation: "sigmoid",
    learningRate: 0.5
};

const TRAIN_CONFIG = {
    samples: 200,          // dots on the sine curve
    stepsPerUpdate: 16,    // examples per gradient update
    updatesPerTick: 20,    // updates per loop iteration
    tickDelayMs: 10,       // pause between iterations so the browser keeps up
    logEvery: 100,         // send a snapshot every N updates
    maxUpdates: 200000
};

// The network sees inputs in [-1, 1] and outputs in [0, 1]
const toInput    = (x) => x / X_RANGE;
const toTarget   = (y) => (y + 1) / 2;
const fromOutput = (t) => 2 * t - 1;

function makeDataset(n) {
    const data = [];
    for (let i = 0; i < n; i++) {
        const x = Math.random() * 2 * X_RANGE - X_RANGE;
        const y = Math.sin(x);
        data.push({
            x,
            y,
            input: new Float32Array([toInput(x)]),
            output: new Float32Array([toTarget(y)])
        });
    }
    return data;
}

const dataset = makeDataset(TRAIN_CONFIG.samples);

let nn;
let update = 0;
let paused = false;
let history = [];        // [{ update, mse }]
let trainingMs = 0;      // time spent actually training (excludes pauses)
let lastTickTime = Date.now();
let lastGradNorm = 0;
let bestMse = Infinity;
let bestUpdate = 0;

// ---------- Static model description (does not change during training) ----------

function buildModelInfo() {
    const L = nn.layersCounts.length;
    let weights = 0, biases = 0;

    for (let l = 0; l < L; l++) {
        const outCount = nn.layersCounts[l];
        const inCount = l > 0 ? nn.layersCounts[l - 1] : nn.inputCount;
        weights += outCount * inCount;
        biases += outCount;
    }

    return {
        name: MODEL_NAME,
        inputCount: nn.inputCount,
        layers: nn.layersCounts.map((size, l) => ({
            size,
            activation: l < L - 1 ? NETWORK_CONFIG.hiddenActivation : NETWORK_CONFIG.outputActivation,
            role: l < L - 1 ? `Hidden ${l + 1}` : "Output"
        })),
        parameters: weights + biases,
        weights,
        biases,
        learningRate: nn.learningRate,
        batchSize: TRAIN_CONFIG.stepsPerUpdate,
        samples: dataset.length,
        maxUpdates: TRAIN_CONFIG.maxUpdates
    };
}

// ---------- Live diagnostics (recomputed at each snapshot) ----------

function gradientNorm(gradW, gradB) {
    let sq = 0;
    for (const layer of gradW)
        for (const row of layer)
            for (let j = 0; j < row.length; j++) sq += row[j] * row[j];
    for (const layer of gradB)
        for (let i = 0; i < layer.length; i++) sq += layer[i] * layer[i];
    return Math.sqrt(sq);
}

function computeStats() {
    const L = nn.layersCounts.length;

    // Per-unit min and max activation over the dataset, used to find stuck units
    const mins = nn.layersCounts.map((n) => new Float32Array(n).fill(Infinity));
    const maxs = nn.layersCounts.map((n) => new Float32Array(n).fill(-Infinity));

    let sumSq = 0, maxAbs = 0;
    let predMin = Infinity, predMax = -Infinity;

    for (const ex of dataset) {
        const acts = nn.forwardPass(ex.input);

        for (let l = 0; l < L; l++) {
            for (let i = 0; i < nn.layersCounts[l]; i++) {
                const v = acts[l][i];
                if (v < mins[l][i]) mins[l][i] = v;
                if (v > maxs[l][i]) maxs[l][i] = v;
            }
        }

        for (let i = 0; i < nn.outputCount; i++) {
            const out = acts[L - 1][i];
            const err = out - ex.output[i];
            sumSq += err * err;
            maxAbs = Math.max(maxAbs, Math.abs(err));
            predMin = Math.min(predMin, fromOutput(out));
            predMax = Math.max(predMax, fromOutput(out));
        }
    }

    const mse = sumSq / dataset.length;

    const stuckPerLayer = mins.map((row, l) => {
        let count = 0;
        for (let i = 0; i < row.length; i++)
            if (maxs[l][i] - row[i] < STUCK_RANGE) count++;
        return count;
    });

    let wSq = 0;
    for (const layer of nn.layersWeights)
        for (const row of layer)
            for (let j = 0; j < row.length; j++) wSq += row[j] * row[j];

    if (mse < bestMse) {
        bestMse = mse;
        bestUpdate = update;
    }

    const ref = history.length ? history[Math.max(0, history.length - TREND_WINDOW)] : null;
    const improvementPct = ref && ref.mse > 0 ? (1 - mse / ref.mse) * 100 : 0;

    return {
        update,
        mse,
        rmse: TARGET_SCALE * Math.sqrt(mse),
        maxAbsError: TARGET_SCALE * maxAbs,
        bestMse,
        bestUpdate,
        improvementPct,
        gradNorm: lastGradNorm,
        weightNorm: Math.sqrt(wSq),
        stuckPerLayer,
        predMin,
        predMax,
        trainingSec: trainingMs / 1000,
        updatesPerSec: trainingMs > 0 ? update / (trainingMs / 1000) : 0
    };
}

function computeCurve() {
    const curve = [];
    for (let k = 0; k < CURVE_POINTS; k++) {
        const x = -X_RANGE + (2 * X_RANGE * k) / (CURVE_POINTS - 1);
        const out = nn.feedForward(new Float32Array([toInput(x)]));
        curve.push([x, fromOutput(out[0])]);
    }
    return curve;
}

function snapshot() {
    return { stats: computeStats(), curve: computeCurve() };
}

// ---------- Training ----------

function resetNetwork() {
    nn = new NeuralNetwork3(NETWORK_CONFIG);
    update = 0;
    trainingMs = 0;
    lastGradNorm = 0;
    bestMse = Infinity;
    bestUpdate = 0;
    history = [];
    history.push({ update: 0, mse: computeStats().mse });
}

function trainOneUpdate() {
    const { gradW, gradB } = nn.createGradients();
    for (let s = 0; s < TRAIN_CONFIG.stepsPerUpdate; s++) {
        const ex = dataset[Math.floor(Math.random() * dataset.length)];
        nn.accumulateGradients(ex.input, ex.output, gradW, gradB);
    }
    lastGradNorm = gradientNorm(gradW, gradB) / TRAIN_CONFIG.stepsPerUpdate;
    nn.applyGradients(gradW, gradB, TRAIN_CONFIG.stepsPerUpdate);
    update++;
}

function trainLoop() {
    const now = Date.now();
    if (!paused) trainingMs += now - lastTickTime;
    lastTickTime = now;

    if (!paused && update < TRAIN_CONFIG.maxUpdates) {
        for (let k = 0; k < TRAIN_CONFIG.updatesPerTick; k++) {
            trainOneUpdate();
            if (update % TRAIN_CONFIG.logEvery === 0) {
                const { stats, curve } = snapshot();
                history.push({ update, mse: stats.mse });
                broadcast({ type: "snapshot", update, mse: stats.mse, curve, stats });
            }
        }
    }
    setTimeout(trainLoop, TRAIN_CONFIG.tickDelayMs);
}

// ---------- Server-Sent Events ----------

const clients = new Set();

function send(res, obj) {
    res.write(`data: ${JSON.stringify(obj)}\n\n`);
}

function broadcast(obj) {
    for (const res of clients) send(res, obj);
}

function buildInit() {
    const { stats, curve } = snapshot();
    return {
        type: "init",
        model: buildModelInfo(),
        points: dataset.map(({ x, y }) => ({ x, y })),
        curve,
        stats,
        history,
        update,
        paused
    };
}

const indexHtml = fs.readFileSync(path.join(__dirname, "public", "index.html"));

const server = http.createServer((req, res) => {
    if (req.method === "GET" && req.url === "/") {
        res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
        res.end(indexHtml);
        return;
    }

    if (req.method === "GET" && req.url === "/events") {
        res.writeHead(200, {
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive"
        });
        clients.add(res);
        send(res, buildInit());
        req.on("close", () => clients.delete(res));
        return;
    }

    if (req.method === "POST" && req.url.startsWith("/api/")) {
        const action = req.url.slice("/api/".length);

        if (action === "pause" || action === "resume") {
            paused = action === "pause";
            broadcast({ type: "status", paused });
        } else if (action === "reset") {
            resetNetwork();
            broadcast(buildInit());
        } else {
            res.writeHead(404);
            res.end("Unknown action");
            return;
        }

        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ ok: true }));
        return;
    }

    res.writeHead(404);
    res.end("Not found");
});

resetNetwork();
lastTickTime = Date.now();
trainLoop();
server.listen(PORT, () => console.log(`Open http://localhost:${PORT} in your browser`));

