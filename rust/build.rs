//! Generates typed Rust shape bindings from ../app.contract into OUT_DIR/shapes.rs.

fn main() {
    contract::build_rust(std::path::Path::new("../app.contract")).expect("contract rust");
}
