mod hnsw;

use hnsw::Graph;

// Simple L2 distance function
fn l2(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum()
}

fn main() {
    println!("HNSW demo starting...");

    // Create an HNSW index:
    // M = 8   → max neighbors per layer
    // ef = 32 → search expansion
    let mut index = Graph::new(8, 32, l2);

    // Insert some sample vectors
    let id_a = index.insert(vec![0.0, 0.0]);
    let id_b = index.insert(vec![1.0, 1.0]);
    let id_c = index.insert(vec![5.0, 0.0]);
    let id_d = index.insert(vec![10.0, 10.0]);

    println!("Inserted points:");
    println!("  A = {}", id_a);
    println!("  B = {}", id_b);
    println!("  C = {}", id_c);
    println!("  D = {}", id_d);

    // Run a search query
    let query = vec![0.2, 0.1];
    println!("\nSearching nearest neighbors to {:?}", query);

    let k = 2;
    let results = index.search(&query, k, 32);

    println!("Results (top {} neighbors):", k);
    for (rank, id) in results.iter().enumerate() {
        let node = &index.nodes[*id];
        println!(
            "  Rank {} → Node {} (vec={:?})",
            rank + 1,
            id,
            node.embedding
        );
    }

    println!("\nDone.");
}
