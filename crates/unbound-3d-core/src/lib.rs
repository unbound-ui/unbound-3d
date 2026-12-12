//! `unbound-3d-core` 初始占位模块。

/// 返回初始空白工作区的问候标识。
pub fn greeting() -> &'static str {
    "hello unbound-3d"
}

#[cfg(test)]
mod tests {
    use super::greeting;

    #[test]
    fn greeting_returns_expected_message() {
        assert_eq!(greeting(), "hello unbound-3d");
    }
}
