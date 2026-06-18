from pathlib import Path
import ast

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


def _parse_scalar(value):
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"null", "none", "~"}:
        return None
    try:
        return ast.literal_eval(value)
    except Exception:
        pass
    for caster in (int, float):
        try:
            return caster(value)
        except Exception:
            continue
    return value


def _strip_comments(line):
    in_single = False
    in_double = False
    for index, char in enumerate(line):
        if char == "'" and not in_double:
            in_single = not in_single
        elif char == '"' and not in_single:
            in_double = not in_double
        elif char == '#' and not in_single and not in_double:
            return line[:index]
    return line


def _tokenize_yaml(text):
    tokens = []
    for raw_line in text.splitlines():
        line = _strip_comments(raw_line).rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(' '))
        stripped = line.strip()
        tokens.append((indent, stripped))
    return tokens


def _parse_block(tokens, index, indent):
    if index >= len(tokens):
        return {}, index
    current_indent, current_text = tokens[index]
    if current_indent < indent:
        return {}, index
    if current_text.startswith('- '):
        result = []
        while index < len(tokens):
            token_indent, token_text = tokens[index]
            if token_indent < indent or not token_text.startswith('- '):
                break
            item_text = token_text[2:].strip()
            if not item_text:
                item, index = _parse_block(tokens, index + 1, token_indent + 2)
                result.append(item)
                continue
            if ': ' in item_text or item_text.endswith(':'):
                pseudo_tokens = [(token_indent + 2, item_text)]
                lookahead = index + 1
                while lookahead < len(tokens) and tokens[lookahead][0] > token_indent:
                    pseudo_tokens.append(tokens[lookahead])
                    lookahead += 1
                item, _ = _parse_block(pseudo_tokens, 0, token_indent + 2)
                result.append(item)
                index = lookahead
                continue
            result.append(_parse_scalar(item_text))
            index += 1
        return result, index
    result = {}
    while index < len(tokens):
        token_indent, token_text = tokens[index]
        if token_indent < indent:
            break
        if token_indent > indent:
            raise ValueError(f"Unexpected indentation near: {token_text}")
        if token_text.startswith('- '):
            raise ValueError(f"Unexpected list item near: {token_text}")
        if ':' not in token_text:
            raise ValueError(f"Expected key/value entry near: {token_text}")
        key, remainder = token_text.split(':', 1)
        key = key.strip()
        remainder = remainder.strip()
        index += 1
        if remainder:
            result[key] = _parse_scalar(remainder)
            continue
        if index < len(tokens) and tokens[index][0] > token_indent:
            child, index = _parse_block(tokens, index, tokens[index][0])
            result[key] = child
        else:
            result[key] = {}
    return result, index


def load_yaml_config(path):
    config_path = Path(path).expanduser().resolve()
    text = config_path.read_text()
    if yaml is not None:
        data = yaml.safe_load(text)
    else:
        tokens = _tokenize_yaml(text)
        data, index = _parse_block(tokens, 0, tokens[0][0] if tokens else 0)
        if index != len(tokens):
            raise ValueError(f"Failed to parse all YAML tokens in {config_path}")
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise TypeError(f"Config at {config_path} must be a YAML mapping.")
    return data


def resolve_path(config_path, value):
    if value is None:
        return None
    base = Path(config_path).expanduser().resolve().parent
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (base / path).resolve()


def load_config_with_base(path, section_name):
    config_path = Path(path).expanduser().resolve()
    root = load_yaml_config(config_path)
    if "train_config" in root:
        train_config_path = resolve_path(config_path, root["train_config"])
        base = load_yaml_config(train_config_path)
    else:
        base = root
    section = root.get(section_name, {})
    if section and not isinstance(section, dict):
        raise TypeError(f"Section '{section_name}' in {config_path} must be a YAML mapping.")
    merged = dict(base)
    merged.update(section)
    return config_path, root, merged
