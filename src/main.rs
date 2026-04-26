mod node;

use node::{Agent, AgentInput, AgentModel, Personality, train_agent};

fn main() {
    let num_agents = 10;
    let rounds = 10;

    // Master defines topic (not used yet but future-ready)
    let topic = vec![0.8, 0.2];

    // Initialize agents
    let mut agents: Vec<Agent> = (0..num_agents)
        .map(|i| Agent {
            id: i,
            belief: rand_value(),
            confidence: 0.5,
            personality: Personality {
                openness: rand_range(0.3, 0.9),
                stubbornness: rand_range(0.1, 0.7),
            },
            model: AgentModel::new(),
        })
        .collect();

    println!("=== INITIAL STATE ===");
    print_beliefs(&agents);

    // ===== SIMULATION =====
    for round in 0..rounds {
        let beliefs: Vec<f32> = agents.iter().map(|a| a.belief).collect();

        for i in 0..agents.len() {
            let neighbors: Vec<f32> = beliefs
                .iter()
                .enumerate()
                .filter(|(idx, _)| *idx != i)
                .map(|(_, &b)| b)
                .collect();

            let input = AgentInput {
                topic: topic.clone(),
                neighbor_beliefs: neighbors,
            };

            agents[i].update(&input);
        }

        println!("\nRound {}", round + 1);
        print_beliefs(&agents);
        println!("Variance: {:.4}", compute_variance(&agents));
    }

    // ===== MASTER CONSENSUS =====
    let consensus = compute_average(&agents);

    println!("\n=== FINAL STATE ===");
    print_beliefs(&agents);
    println!("Consensus: {:.4}", consensus);

    // ===== TRAINING PHASE =====
    println!("\n=== TRAINING AGENTS ===");

    for agent in agents.iter_mut() {
        train_agent(agent, consensus);
    }

    println!("Training complete.");
}

use rand::Rng;

fn rand_value() -> f32 {
    let mut rng = rand::random_range(-1.0..1.0);
    rng
}

fn rand_range(min: f32, max: f32) -> f32 {
    let mut rng = rand::random_range(min..max);
    rng
}

fn print_beliefs(agents: &Vec<node::Agent>) {
    let beliefs: Vec<String> = agents.iter().map(|a| format!("{:.2}", a.belief)).collect();

    println!("[{}]", beliefs.join(", "));
}

fn compute_average(agents: &Vec<node::Agent>) -> f32 {
    agents.iter().map(|a| a.belief).sum::<f32>() / agents.len() as f32
}

fn compute_variance(agents: &Vec<node::Agent>) -> f32 {
    let mean = compute_average(agents);
    agents
        .iter()
        .map(|a| (a.belief - mean).powi(2))
        .sum::<f32>()
        / agents.len() as f32
}
