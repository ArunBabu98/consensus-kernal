/*
    Node - For the first iteration, node will be a simple AI agent.

    ***** Input (5) → Hidden (8) → Output (1)
*/

use autodiff_nd::engine::Tensor;
use autodiff_nd::engine::mse_loss;
use autodiff_nd::linear::Linear;
use autodiff_nd::module::Module;
use autodiff_nd::optimizers::{Adam, Optimizer};

pub struct AgentModel {
    pub l1: Linear,
    pub l2: Linear,
}

impl AgentModel {
    pub fn new() -> Self {
        Self {
            l1: Linear::new(5, 8),
            l2: Linear::new(8, 1),
        }
    }

    pub fn forward(&self, input: &Tensor) -> Tensor {
        let h = self.l1.forward(input).tanh();
        self.l2.forward(&h).tanh()
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.l1
            .parameters()
            .into_iter()
            .chain(self.l2.parameters())
            .collect()
    }
}

pub struct Personality {
    pub openness: f32,
    pub stubbornness: f32,
}

pub struct Agent {
    pub id: usize,
    pub belief: f32,
    pub confidence: f32,
    pub personality: Personality,
    pub model: AgentModel,
}

pub struct AgentInput {
    pub topic: Vec<f32>,
    pub neighbor_beliefs: Vec<f32>,
}

pub struct AgentOutput {
    pub new_belief: f32,
    pub new_confidence: f32,
}

impl Agent {
    pub fn update(&mut self, input: &AgentInput) -> AgentOutput {
        let avg_neighbor =
            input.neighbor_beliefs.iter().sum::<f32>() / input.neighbor_beliefs.len() as f32;

        // Build the NN input

        let input_vec = vec![
            self.belief,
            avg_neighbor,
            self.confidence,
            self.personality.openness,
            self.personality.stubbornness,
        ];

        let inp = Tensor::new(input_vec.into_iter().map(|v| v as f64).collect(), &[1, 5]);

        // Forward pass

        let out = self.model.forward(&inp);

        let delta = out.data()[[0, 0]] as f32;

        // update

        let mut new_belief = self.belief + delta;

        new_belief = new_belief.clamp(-1.0, 1.0);
        let new_confidence = (self.confidence + delta.abs()).clamp(0.0, 1.0);

        self.belief = new_belief;
        self.confidence = new_confidence;

        AgentOutput {
            new_belief,
            new_confidence,
        }
    }
}

pub fn train_agent(agent: &mut Agent, target: f32) {
    let params = agent.model.parameters();
    let mut opt = Adam::new(params, 0.01, 0.9, 0.999, 1e-8);

    opt.zero_grad();

    let input_vec = vec![
        agent.belief,
        agent.belief, // simple placeholder
        agent.confidence,
        agent.personality.openness,
        agent.personality.stubbornness,
    ];

    let inp = Tensor::new(input_vec.into_iter().map(|v| v as f64).collect(), &[1, 5]);
    let pred = agent.model.forward(&inp);

    let tgt = Tensor::new(vec![target as f64], &[1, 1]);

    let loss = mse_loss(&pred, &tgt);

    loss.backward();
    opt.step();
}
