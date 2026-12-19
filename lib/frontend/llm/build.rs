// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn main() -> Result<(), Box<dyn std::error::Error>> {
    build_protos()?;
    if std::env::var_os("CARGO_FEATURE_SILEX_CONFIDENTIAL").is_some() {
        build_silex_confidential()?;
    }

    Ok(())
}

fn build_protos() -> Result<(), Box<dyn std::error::Error>> {
    tonic_build::configure()
        .type_attribute(".", "#[derive(serde::Serialize,serde::Deserialize)]")
        .compile_protos(&["src/grpc/protos/kserve.proto"], &["src/grpc/protos"])?;
    Ok(())
}

fn build_silex_confidential() -> Result<(), Box<dyn std::error::Error>> {
    use std::path::PathBuf;
    use std::process::Command;

    println!("cargo:rerun-if-env-changed=SILEX_CONFIDENTIAL_LIB_DIR");
    println!("cargo:rerun-if-env-changed=SILEX_CONFIDENTIAL_SRC_DIR");
    println!("cargo:rerun-if-env-changed=SILEXC");

    if let Ok(lib_dir) = std::env::var("SILEX_CONFIDENTIAL_LIB_DIR") {
        let lib_path = PathBuf::from(&lib_dir).join("libdynamo_confidential.a");
        if !lib_path.is_file() {
            return Err(format!(
                "SILEX_CONFIDENTIAL_LIB_DIR={} does not contain libdynamo_confidential.a",
                lib_dir
            )
            .into());
        }
        println!("cargo:rerun-if-changed={}", lib_path.display());
        println!("cargo:rustc-link-search=native={lib_dir}");
        println!("cargo:rustc-link-lib=static=dynamo_confidential");
        return Ok(());
    }

    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR")?);
    let out_dir = PathBuf::from(std::env::var("OUT_DIR")?);
    let sibling_silex = manifest_dir.join("../../../../silex");

    let silexc = if let Ok(path) = std::env::var("SILEXC") {
        PathBuf::from(path)
    } else if sibling_silex.join("target/release/silexc").is_file() {
        sibling_silex.join("target/release/silexc")
    } else if sibling_silex.join("target/debug/silexc").is_file() {
        sibling_silex.join("target/debug/silexc")
    } else {
        PathBuf::from("silexc")
    };

    let src_dir = if let Ok(path) = std::env::var("SILEX_CONFIDENTIAL_SRC_DIR") {
        PathBuf::from(path)
    } else {
        sibling_silex.join("benchmarks/dynamo-confidential/silex")
    };

    if silexc.is_file() {
        println!("cargo:rerun-if-changed={}", silexc.display());
    }
    let policy_path = src_dir.join("silex.toml");
    if policy_path.is_file() {
        println!("cargo:rerun-if-changed={}", policy_path.display());
    }

    const MODULES: &[&str] = &[
        "padding",
        "enclave_guardrail",
        "receipts",
        "peer_attestation",
    ];

    let mut objects = Vec::with_capacity(MODULES.len());
    for module in MODULES {
        let src = src_dir.join(format!("{module}.sx"));
        println!("cargo:rerun-if-changed={}", src.display());
        let status = Command::new(&silexc)
            .arg("build")
            .arg(&src)
            .arg("--out")
            .arg(&out_dir)
            .arg("--emit=obj")
            .status()
            .map_err(|err| format!("failed to run {}: {err}", silexc.display()))?;
        if !status.success() {
            return Err(format!("`silexc build {}` failed with {status}", src.display()).into());
        }
        objects.push(out_dir.join(format!("{module}.o")));
    }

    let archive = out_dir.join("libdynamo_confidential.a");
    if archive.exists() {
        std::fs::remove_file(&archive)?;
    }
    let mut ar_cmd = Command::new("ar");
    ar_cmd.arg("rcs").arg(&archive);
    for obj in &objects {
        ar_cmd.arg(obj);
    }
    let status = ar_cmd
        .status()
        .map_err(|err| format!("failed to run `ar rcs`: {err}"))?;
    if !status.success() {
        return Err(format!("`ar rcs {}` failed with {status}", archive.display()).into());
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=dynamo_confidential");
    Ok(())
}
