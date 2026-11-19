class NeuralNetwork2 {
    constructor (inputCount, hiddenCount, outputCount, activFunction = relu) {
        this.inputCount = inputCount;
        this.hiddenCount = hiddenCount;
        this.outputCount = outputCount;
        this.activFunction = activFunction;
        this.learningRate = 0.1;

        this.hiddenWeights = Array.from(
            {
                length: this.hiddenCount
            },
            () => new Float32Array(this.inputCount).fill(0).map(
                (v) => Math.random()
            )
        );

        this.hiddenBiases = new Float32Array(this.hiddenCount).fill(0).map(
            (v) => Math.random()
        );

        this.outputWeights = Array.from(
            {
                length: this.outputCount
            },
            () => new Float32Array(this.hiddenCount).fill(0).map(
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

        let activationHidden = new Float32Array(this.hiddenCount);
        for (let i = 0; i < this.hiddenCount; i++) {
            activationHidden[i] = this.hiddenBiases[i];
            for (let j = 0; j < this.inputCount; j++) {
                activationHidden[i] += this.hiddenWeights[i][j] * inputs[j];
            }
            activationHidden[i] = this.activFunction(activationHidden[i]);
        }

        let activationOutput = new Float32Array(this.outputCount);
        for (let i = 0; i < this.outputCount; i++) {
            activationOutput[i] = this.outputBiases[i];
            for (let j = 0; j < this.hiddenCount; j++) {
                activationOutput[i] += this.outputWeights[i][j] * activationHidden[j];
            }
            activationOutput[i] = this.activFunction(activationOutput[i]);
        }

        return activationOutput;
    }
}

function relu(a) {
    return Math.max(0, a)
}

let trainingExamples = [
    {
        input: new Float32Array([0, 0]),
        output: new Float32Array([1, 0])
    },
    {
        input: new Float32Array([0, 1]),
        output: new Float32Array([1, 0]),
    },
    {
        input: new Float32Array([1, 0]),
        output: new Float32Array([1, 0]),
    },
    {
        input: new Float32Array([1, 1]),
        output: new Float32Array([0, 1]),
    }
]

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

function getNudges(input, expected, nudgeWeightsHidden, nudgeBiasesHidden, nudgeWeightsOutput, nudgeBiasesOutput) {
    // Computation of the Output

    let activationHidden = new Float32Array(nn.hiddenCount);
    for (let i = 0; i < nn.hiddenCount; i++) {
        activationHidden[i] = nn.hiddenBiases[i];
        for (let j = 0; j < nn.inputCount; j++) {
            activationHidden[i] += nn.hiddenWeights[i][j] * input[j];
        }
        activationHidden[i] = nn.activFunction(activationHidden[i]);
    }

    let activationOutput = new Float32Array(nn.outputCount);
    for (let i = 0; i < nn.outputCount; i++) {
        activationOutput[i] = nn.outputBiases[i];
        for (let j = 0; j < nn.hiddenCount; j++) {
            activationOutput[i] += nn.outputWeights[i][j] * activationHidden[j];
        }
        activationOutput[i] = nn.activFunction(activationOutput[i]);
    }

    // First Nudge output weight and biases
    // Then find the nudges for the previous activation layer
    // Use those activation nudges for nudging the weights and biases for the hidden layer

    // Weight and Bias Nudges only.
    let nudgePrevActivation = new Float32Array(nn.hiddenCount);
    for (let i = 0; i < nn.outputCount; i++) {
        let error = expected[i] - activationOutput[i];
        
        for (let j = 0 ; j < nn.hiddenCount; j++) {
            // Change Weight is proportional to input
            nudgeWeightsOutput[i][j] += activationHidden[j] * error;
            nudgePrevActivation[j] += nn.outputWeights[i][j] * error;
        }

        nudgeBiasesOutput[i] += error;
    }

    for (let i = 0; i < nn.hiddenCount; i++) {
        for (let j = 0 ; j < nn.inputCount; j++) {
            // Change Weight is proportional to input
            nudgeWeightsHidden[i][j] += input[j] * nudgePrevActivation[i];
        }

        nudgeBiasesHidden[i] += nudgePrevActivation[i];
    }
}

function applyNudges(nudgeWeightsHidden, nudgeBiasesHidden, nudgeWeightsOutput, nudgeBiasesOutput) {
    for (let i = 0; i < nn.hiddenCount; i++) {
        for (let j = 0; j < nn.inputCount; j++) {
            nn.hiddenWeights[i][j] += nudgeWeightsHidden[i][j] * nn.learningRate;
        }
        nn.hiddenBiases[i] += nudgeBiasesHidden[i] * nn.learningRate;
    }
    
    for (let i = 0; i < nn.outputCount; i++) {
        for (let j = 0; j < nn.hiddenCount; j++) {
            nn.outputWeights[i][j] += nudgeWeightsOutput[i][j] * nn.learningRate;
        }
        nn.outputBiases[i] += nudgeBiasesOutput[i] * nn.learningRate;
    }
}

function calculateErrorSum(error) {
    let total = 0;

    for (let i = 0; i < error.length; i++) {
        total += error[i] ** 2;
    }

    return total;
}

let nn = new NeuralNetwork2(2, 3, 2);

console.log("=====================================");
console.log(" Simple Neural Network")
console.log("=====================================");
console.log("\nThis neural network has 2 input neurons, 1 hidden layer with 3 neurons, and 2 output neurons.");
console.log("\nTraining");

// Training
const TRAINING_UPDATES = 100;
const TRAINING_STEPS_PER_UPDATE = 2;

for (let i = 0; i < TRAINING_UPDATES; i++) {
    let nudgeWeightsHidden = Array.from(
        {
            length: nn.hiddenCount
        },
        () => new Float32Array(nn.inputCount).fill(0)
    );
    let nudgeBiasesHidden = new Float32Array(nn.hiddenCount).fill(0);

    let nudgeWeightsOutput = Array.from(
        {
            length: nn.outputCount
        },
        () => new Float32Array(nn.hiddenCount).fill(0)
    );
    let nudgeBiasesOutput = new Float32Array(nn.outputCount).fill(0);

    let totalErrorRate = 0;

    for (let j = 0; j < TRAINING_STEPS_PER_UPDATE; j++) {
        let exampleID = Math.floor(Math.random() * trainingExamples.length);
        let example = trainingExamples[exampleID];
    
        let ff = nn.feedForward(example.input);
        let error = getError(example.output, ff);
        totalErrorRate += calculateErrorSum(error);

        getNudges(example.input, example.output, nudgeWeightsHidden, nudgeBiasesHidden, nudgeWeightsOutput, nudgeBiasesOutput);
    }

    // console.log("Total Error Rate: " + totalErrorRate);

    applyNudges(nudgeWeightsHidden, nudgeBiasesHidden, nudgeWeightsOutput, nudgeBiasesOutput);
    nn.learningRate *= 0.99;
}

console.log("\nDone Training!\n")

function parseOutput (out) {
    if (out[0] > out[1])
        return "0";
    else
        return "1";
}

for (let i = 0; i < trainingExamples.length; i++) {
    let ex = trainingExamples[i];
    let s = `${ex.input[0]} AND ${ex.input[1]} = `;
    let ff = nn.feedForward(ex.input);
    let po = parseOutput(ff);
    s += po;
    console.log(s);
}

