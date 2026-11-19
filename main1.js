class NeuralNetwork1 {
    constructor (inputCount, outputCount, activFunction = relu) {
        this.inputCount = inputCount;
        this.outputCount = outputCount;
        this.activFunction = activFunction;
        this.learningRate = 0.1;

        this.outputWeights = Array.from(
            {
                length: this.outputCount
            },
            () => new Float32Array(this.inputCount).fill(0).map(
                (v) => Math.random()
            )
        );

        this.outputBiases = new Float32Array(this.outputCount).fill(0).map(
            (v) => Math.random()
        );
    }

    feedForward (inputs) {
        if (inputs.length != this.inputCount) {
            throw new Error("Invalid Length of inputs");
        }

        let activation = new Float32Array(this.outputCount);
        for (let i = 0; i < this.outputCount; i++) {
            activation[i] = this.outputBiases[i];
            for (let j = 0; j < this.inputCount; j++) {
                activation[i] += this.outputWeights[i][j] * inputs[j];
            }
        }

        return activation;
    }
}

function relu(a) {
    return Math.max(0, a)
}

let nn = new NeuralNetwork2(2, 2);

let trainingExamples = [
    {
        input: new Float32Array([0, 0]),
        output: new Float32Array([0, 1])
    },
    {
        input: new Float32Array([0, 1]),
        output: new Float32Array([1, 1]),
    },
    {
        input: new Float32Array([1, 0]),
        output: new Float32Array([1, 1]),
    },
    {
        input: new Float32Array([1, 1]),
        output: new Float32Array([2, 1]),
    }
]

console.log(nn);
console.log(nn.feedForward(new Float32Array([0, 0])));

function getError(output, expected) {
    if (output.length != expected.length) {
        throw new Error("Invalid Length");
    }

    let error = new Float32Array(output.length);
    for (let i = 0; i < output.length; i++) {
        error[i] = output[i] - expected[i];
    }

    return error;
}

function getNudges(input, output, expected, nudgeWeights, nudgeBiases) {
    if (output.length != expected.length) {
        throw new Error("Invalid Length");
    }

    // Weight and Bias Nudges only.
    for (let i = 0; i < nn.outputCount; i++) {
        let error = expected[i] - output[i];
        
        for (let j = 0 ; j < nn.inputCount; j++) {
            // Change Weight is proportional to input
            nudgeWeights[i][j] += input[j] * error;
        }

        nudgeBiases[i] += error;
    }
}

function applyNudges(nudgeWeights, nudgeBiases) {
    for (let i = 0; i < nn.outputCount; i++) {
        for (let j = 0; j < nn.inputCount; j++) {
            nn.outputWeights[i][j] += nudgeWeights[i][j] * nn.learningRate;
        }
        nn.outputBiases[i] += nudgeBiases[i] * nn.learningRate;
    }
}

function calculateErrorSum(error) {
    let total = 0;

    for (let i = 0; i < error.length; i++) {
        total += error[i] ** 2;
    }

    return total;
}

// Training
const TRAINING_UPDATES = 30;
const TRAINING_STEPS_PER_UPDATE = 10;

for (let i = 0; i < TRAINING_UPDATES; i++) {
    let nudgeWeights = Array.from(
        {
            length: nn.outputCount
        },
        () => new Float32Array(nn.inputCount).fill(0)
    );
    let nudgeBiases = new Float32Array(nn.outputCount).fill(0);
    let totalErrorRate = 0;

    for (let j = 0; j < TRAINING_STEPS_PER_UPDATE; j++) {
        let exampleID = Math.floor(Math.random() * trainingExamples.length);
        let example = trainingExamples[exampleID];
    
        // console.log(example);
    
        let ff = nn.feedForward(example.input);
        let error = getError(example.output, ff);
        totalErrorRate += calculateErrorSum(error);

        // console.log(ff);
        // console.log(error);

        getNudges(example.input, ff, example.output, nudgeWeights, nudgeBiases);
    }

    console.log("Total Error Rate: " + totalErrorRate);

    applyNudges(nudgeWeights, nudgeBiases);
}

console.log(nn);
console.log(nn.feedForward(new Float32Array([0, 0])));


