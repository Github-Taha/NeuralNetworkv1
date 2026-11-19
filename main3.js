// ============================================================
//  Activation functions and their derivatives
//  Derivatives are written in terms of the output a = f(z)
// ============================================================

function stableSigmoid(x) {
    if (x >= 0) {
        return 1 / (1 + Math.exp(-x));
    } else {
        const z = Math.exp(x);
        return z / (1 + z);
    }
}

function sigmoidDerivative(a) {
    return a * (1 - a);
}

function relu(x) {
    return Math.max(0, x);
}

function reluDerivative(a) {
    return a > 0 ? 1 : 0;
}

// Each entry bundles everything a layer needs for that activation
const ACTIVATIONS = {
    relu: {
        activ: relu,
        deriv: reluDerivative,
        initScale: (inCount) => Math.sqrt(2 / inCount), // He initialization
        initBias: 0.01                                  // small positive bias keeps units alive
    },
    sigmoid: {
        activ: stableSigmoid,
        deriv: sigmoidDerivative,
        initScale: (inCount) => Math.sqrt(1 / inCount), // Xavier initialization
        initBias: 0
    }
};

function getActivation(name) {
    const key = String(name).toLowerCase();
    if (!Object.prototype.hasOwnProperty.call(ACTIVATIONS, key)) {
        throw new Error(`Unknown activation "${name}". Use "relu" or "sigmoid".`);
    }
    return ACTIVATIONS[key];
}

// ============================================================
//  Neural network
// ============================================================

class NeuralNetwork3 {
    constructor({
        inputCount,
        hiddenCounts,
        outputCount,
        hiddenActivation = "relu",
        outputActivation = "sigmoid",
        learningRate = 0.5
    }) {
        this.inputCount = inputCount;
        this.hiddenCounts = hiddenCounts;
        this.outputCount = outputCount;
        this.learningRate = learningRate;

        this.layersCounts = [...hiddenCounts, outputCount];
        const L = this.layersCounts.length;

        const hiddenSpec = getActivation(hiddenActivation);
        const outputSpec = getActivation(outputActivation);

        this.activs = new Array(L);
        this.derivs = new Array(L);
        this.layersWeights = new Array(L);
        this.layersBiases = new Array(L);

        for (let l = 0; l < L; l++) {
            const spec = l < L - 1 ? hiddenSpec : outputSpec;
            const outCount = this.layersCounts[l];
            const inCount = l > 0 ? this.layersCounts[l - 1] : this.inputCount;

            this.activs[l] = spec.activ;
            this.derivs[l] = spec.deriv;

            const scale = spec.initScale(inCount);
            this.layersWeights[l] = Array.from({ length: outCount }, () =>
                new Float32Array(inCount).map(() => (Math.random() * 2 - 1) * scale)
            );
            this.layersBiases[l] = new Float32Array(outCount).fill(spec.initBias);
        }
    }

    // Returns the activations of every layer: acts[0] is the first hidden layer,
    // acts[L-1] is the output layer
    forwardPass(inputs) {
        if (inputs.length !== this.inputCount) {
            throw new Error(`Expected ${this.inputCount} inputs, got ${inputs.length}`);
        }

        const L = this.layersCounts.length;
        const acts = new Array(L);

        for (let l = 0; l < L; l++) {
            const prev = l > 0 ? acts[l - 1] : inputs;
            const outCount = this.layersCounts[l];
            const inCount = prev.length;

            acts[l] = new Float32Array(outCount);
            for (let i = 0; i < outCount; i++) {
                let sum = this.layersBiases[l][i];
                const w = this.layersWeights[l][i];
                for (let j = 0; j < inCount; j++)
                    sum += w[j] * prev[j];
                acts[l][i] = this.activs[l](sum);
            }
        }

        return acts;
    }

    feedForward(inputs) {
        const acts = this.forwardPass(inputs);
        return acts[acts.length - 1];
    }

    // Zeroed gradient buffers with the same shape as the weights and biases
    createGradients() {
        const gradW = this.layersCounts.map((outCount, l) => {
            const inCount = l > 0 ? this.layersCounts[l - 1] : this.inputCount;
            return Array.from({ length: outCount }, () => new Float32Array(inCount));
        });
        const gradB = this.layersCounts.map((count) => new Float32Array(count));
        return { gradW, gradB };
    }

    // Backpropagation: adds this example's gradients into gradW and gradB
    accumulateGradients(input, expected, gradW, gradB) {
        const L = this.layersCounts.length;
        const outL = L - 1;
        const acts = this.forwardPass(input);

        // Output-layer delta: (target - output) * f'(output)
        const deltas = new Array(L);
        deltas[outL] = new Float32Array(this.outputCount);
        for (let i = 0; i < this.outputCount; i++) {
            const a = acts[outL][i];
            deltas[outL][i] = (expected[i] - a) * this.derivs[outL](a);
        }

        for (let l = outL; l >= 0; l--) {
            const outCount = this.layersCounts[l];
            const prev = l > 0 ? acts[l - 1] : input;
            const inCount = prev.length;

            for (let i = 0; i < outCount; i++) {
                const d = deltas[l][i];
                for (let j = 0; j < inCount; j++)
                    gradW[l][i][j] += d * prev[j];
                gradB[l][i] += d;
            }

            // Propagate the delta back to the previous layer
            if (l > 0) {
                const prevCount = this.layersCounts[l - 1];
                deltas[l - 1] = new Float32Array(prevCount);
                for (let j = 0; j < prevCount; j++) {
                    let sum = 0;
                    for (let i = 0; i < outCount; i++)
                        sum += this.layersWeights[l][i][j] * deltas[l][i];
                    deltas[l - 1][j] = sum * this.derivs[l - 1](acts[l - 1][j]);
                }
            }
        }
    }

    // Moves weights and biases by the averaged gradient
    applyGradients(gradW, gradB, batchSize) {
        const scale = this.learningRate / batchSize;

        for (let l = 0; l < this.layersCounts.length; l++) {
            for (let i = 0; i < this.layersCounts[l]; i++) {
                const w = this.layersWeights[l][i];
                const gw = gradW[l][i];
                for (let j = 0; j < w.length; j++)
                    w[j] += gw[j] * scale;
                this.layersBiases[l][i] += gradB[l][i] * scale;
            }
        }
    }

    countParameters() {
        let total = 0;
        for (let l = 0; l < this.layersCounts.length; l++) {
            const outCount = this.layersCounts[l];
            const inCount = l > 0 ? this.layersCounts[l - 1] : this.inputCount;
            total += outCount * inCount + outCount;
        }
        return total;
    }
}

// ============================================================
//  Error helpers
// ============================================================

function getError(output, expected) {
    if (output.length !== expected.length) {
        throw new Error("Invalid Length");
    }

    const error = new Float32Array(output.length);
    for (let i = 0; i < output.length; i++)
        error[i] = output[i] - expected[i];

    return error;
}

function calculateErrorSum(error) {
    let total = 0;
    for (let i = 0; i < error.length; i++)
        total += error[i] ** 2;
    return total;
}

// Mean squared error per example, measured on normalized targets
function meanSquaredError(nn, examples) {
    let total = 0;
    for (const ex of examples) {
        const out = nn.feedForward(ex.input);
        total += calculateErrorSum(getError(out, ex.output));
    }
    return total / examples.length;
}

// ============================================================
//  Data: learn y = sin(x) on [-5, 5]
//  Inputs are scaled to [-1, 1] and targets to [0, 1] so a sigmoid output fits.
// ============================================================

const X_RANGE = 5;

function toNormalizedInput(x) { return x / X_RANGE; }     // [-5, 5] -> [-1, 1]
function toNormalizedTarget(y) { return (y + 1) / 2; }    // [-1, 1] -> [0, 1]
function fromNormalizedTarget(t) { return 2 * t - 1; }    // [0, 1] -> [-1, 1]

const trainingExamples = [];
for (let i = 0; i < 1000; i++) {
    const x = Math.random() * 2 * X_RANGE - X_RANGE;
    trainingExamples.push({
        input: new Float32Array([toNormalizedInput(x)]),
        output: new Float32Array([toNormalizedTarget(Math.sin(x))])
    });
}

// ============================================================
//  Configuration
// ============================================================

const NETWORK_CONFIG = {
    inputCount: 1,
    hiddenCounts: [10, 15, 10],
    outputCount: 1,
    hiddenActivation: "relu",      // "relu" or "sigmoid"
    outputActivation: "sigmoid",   // use "sigmoid" for regression; "relu" can die here
    learningRate: 0.5
};

const TRAINING_CONFIG = {
    stepsPerUpdate: 16,      // examples per gradient update
    maxUpdates: 200000,      // safety limit
    errorThreshold: 0.001,   // mean squared error on normalized targets
    logEvery: 500            // how often to measure error and check for stopping
};

// ============================================================
//  Training and reporting
// ============================================================

function train(nn, examples, cfg) {
    const start = performance.now();

    for (let update = 0; update <= cfg.maxUpdates; update++) {
        const { gradW, gradB } = nn.createGradients();

        for (let s = 0; s < cfg.stepsPerUpdate; s++) {
            const ex = examples[Math.floor(Math.random() * examples.length)];
            nn.accumulateGradients(ex.input, ex.output, gradW, gradB);
        }

        nn.applyGradients(gradW, gradB, cfg.stepsPerUpdate);

        if (update % cfg.logEvery === 0) {
            const mse = meanSquaredError(nn, examples);
            console.log(`[Update ${update}] MSE: ${mse.toFixed(6)}`);

            if (mse < cfg.errorThreshold) {
                console.log("\nTraining Finished.");
                console.log(" MSE: " + mse);
                console.log(" Updates: " + update);
                console.log(" Training Time: " + (performance.now() - start).toFixed(1) + "ms");
                return true;
            }
        }
    }

    console.log("\nStopped: reached maximum number of updates.");
    return false;
}

// Fixed test points so the pre- and post-training runs are comparable
const testXs = [-4, -2, 0.5, 2, 4];

function printRuns(nn, label) {
    console.log(label);
    for (const x of testXs) {
        const out = nn.feedForward(new Float32Array([toNormalizedInput(x)]));
        const pred = fromNormalizedTarget(out[0]);
        console.log(` X: ${x.toFixed(6)}. Y: ${Math.sin(x).toFixed(6)}. NN: ${pred.toFixed(6)}`);
    }
}

// ============================================================
//  Main
// ============================================================

const nn = new NeuralNetwork3(NETWORK_CONFIG);

console.log(`Hidden: ${NETWORK_CONFIG.hiddenActivation}, Output: ${NETWORK_CONFIG.outputActivation}\n`);

printRuns(nn, "Pre Trained Run");

console.log("\nStarting Training...\n");
train(nn, trainingExamples, TRAINING_CONFIG);

console.log("\n======== Neural Network 3.0 =========");
console.log(" Input Neurons: " + nn.inputCount);
console.log(" Hidden Layers: ");
for (let i = 0; i < nn.hiddenCounts.length; i++)
    console.log(`  Layer ${i + 1}: ${nn.hiddenCounts[i]} (${NETWORK_CONFIG.hiddenActivation})`);
console.log(" Output Neurons: " + nn.outputCount + ` (${NETWORK_CONFIG.outputActivation})`);
console.log("\nTotal Parameters: " + nn.countParameters());

printRuns(nn, "\nPost Trained Run");
