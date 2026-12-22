use super::Error;
use core::{ops::RangeInclusive, str::FromStr};

// An unquoted # starts a comment at the start of a line or after whitespace.
// Quotes have no backslash escape syntax.
fn strip_comment(line: &str) -> &str {
    let mut quote = None;
    for (i, byte) in line.bytes().enumerate() {
        match (quote, byte) {
            (Some(end), _) if byte == end => quote = None,
            (None, b'\'' | b'"') => quote = Some(byte),
            (None, b'#') if i == 0 || line.as_bytes()[i - 1].is_ascii_whitespace() => {
                return &line[..i];
            }
            _ => {}
        }
    }
    line
}

fn quoted(text: &str) -> Result<Option<(&str, &str)>, Error> {
    let Some(delimiter @ ('\'' | '"')) = text.chars().next() else {
        return Ok(None);
    };
    text[1..]
        .split_once(delimiter)
        .map(Some)
        .ok_or(Error::Syntax)
}

fn entry(line: &str) -> Result<(&str, Option<&str>), Error> {
    let (key, value) = if let Some((key, rest)) = quoted(line)? {
        let rest = rest.trim_start_matches(' ');
        (key, rest.strip_prefix(':').ok_or(Error::Syntax)?)
    } else {
        let (key, value) = line.split_once(':').ok_or(Error::Syntax)?;
        (key.trim_end_matches(' '), value)
    };
    // Only a bare key can introduce a section. A quoted "" is a scalar.
    if value.is_empty() {
        return Ok((key, None));
    }
    if !value.starts_with(' ') {
        return Err(Error::Syntax);
    }
    let value = value.trim_start_matches(' ');
    match quoted(value)? {
        None => Ok((key, Some(value))),
        Some((literal, "")) => Ok((key, Some(literal))),
        // A second token after a quoted value must never be ignored.
        Some(_) => Err(Error::Syntax),
    }
}

/// One level of a mapping. Child mappings borrow the corresponding lines
/// of the input. Every field must be consumed exactly once, in any order.
#[derive(Clone, Copy, Default)]
struct Field<'a> {
    key: &'a str,
    scalar: Option<&'a str>,
    children: &'a str,
}

#[derive(Default)]
pub(super) struct Map<'a> {
    fields: [Field<'a>; 12],
    len: usize,
}

impl<'a> Map<'a> {
    pub(super) fn read(text: &'a str, root: bool) -> Result<Self, Error> {
        let mut map = Self::default();
        let mut indent = root.then_some(0);
        let mut end = 0;
        let mut child_start = 0;
        for raw in text.split_inclusive('\n') {
            end += raw.len();
            let line = raw.strip_suffix('\n').unwrap_or(raw);
            let line = line.strip_suffix('\r').unwrap_or(line);
            if root && line.bytes().any(|b| b.is_ascii_control() && b != b'\t') {
                return Err(Error::Syntax);
            }
            let body = line.trim_start_matches(' ');
            if body.is_empty() || body.starts_with('#') {
                continue;
            }
            let spaces = line.len() - body.len();
            let level = *indent.get_or_insert(spaces);
            if spaces > level && map.len != 0 {
                map.fields[map.len - 1].children = &text[child_start..end];
                continue;
            }
            let body = strip_comment(body).trim_end_matches([' ', '\t']);
            if spaces != level || body.contains('\t') {
                return Err(Error::Syntax);
            }
            let (key, scalar) = entry(body)?;
            if map.len == map.fields.len() || map.has(key) {
                return Err(Error::Unexpected);
            }
            map.fields[map.len] = Field {
                key,
                scalar,
                children: "",
            };
            map.len += 1;
            child_start = end;
        }
        Ok(map)
    }

    fn take(&mut self, key: &'static str) -> Result<Field<'a>, Error> {
        let i = self.fields[..self.len]
            .iter()
            .position(|f| f.key == key)
            .ok_or(Error::Missing(key))?;
        let field = self.fields[i];
        self.len -= 1;
        self.fields[i] = self.fields[self.len];
        Ok(field)
    }

    fn section_body(&mut self, key: &'static str) -> Result<&'a str, Error> {
        let field = self.take(key)?;
        if field.scalar.is_some() {
            return Err(Error::Value(key));
        }
        Ok(field.children)
    }

    pub(super) fn section(&mut self, key: &'static str) -> Result<Self, Error> {
        Self::read(self.section_body(key)?, false)
    }

    pub(super) fn optional_body(&mut self, key: &'static str) -> Result<Option<&'a str>, Error> {
        self.has(key).then(|| self.section_body(key)).transpose()
    }

    pub(super) fn value(&mut self, key: &'static str) -> Result<&'a str, Error> {
        let field = self.take(key)?;
        if !field.children.is_empty() {
            return Err(Error::Value(key));
        }
        Ok(field.scalar.unwrap_or_default())
    }

    pub(super) fn number<T: FromStr + PartialOrd>(
        &mut self,
        key: &'static str,
        range: RangeInclusive<T>,
    ) -> Result<T, Error> {
        self.value(key)?
            .parse()
            .ok()
            .filter(|n| range.contains(n))
            .ok_or(Error::Value(key))
    }

    pub(super) fn check(&mut self, key: &'static str, expected: &str) -> Result<(), Error> {
        if self.value(key)? != expected {
            return Err(Error::Value(key));
        }
        Ok(())
    }

    pub(super) fn finish(self) -> Result<(), Error> {
        if self.len != 0 {
            return Err(Error::Unexpected);
        }
        Ok(())
    }

    pub(super) fn has(&self, key: &str) -> bool {
        self.fields[..self.len].iter().any(|f| f.key == key)
    }

    pub(super) fn optional(&mut self, key: &'static str, expected: &str) -> Result<(), Error> {
        if self.has(key) {
            self.check(key, expected)?;
        }
        Ok(())
    }
}
