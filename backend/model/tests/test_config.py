"""
Tests for the config.py module

Following Python test design patterns:
- Organization in classes by functionality
- Use of fixtures for setup/teardown
- Descriptive and clear names
- Isolated and independent tests
"""
import json
import pytest
from pathlib import Path
from pydantic import ValidationError

from backend.model.config import ModelConfig, ModelsEnv, read_env_file


class TestModelConfigStringValidation:
    """Tests for string field validation (name, model, key)"""

    def test_string_vazia_deve_falhar(self):
        """Tests that empty strings are rejected"""
        with pytest.raises(ValidationError) as exc_info:
            ModelConfig(
                name="",
                model="test-model",
                temperature=0.5,
                key="test-key",
                max_tokens=2048
            )
        
        error = exc_info.value.errors()[0]
        assert "Cannot be an empty string" in error["msg"]

    def test_string_apenas_espacos_deve_falhar(self):
        """Tests that strings containing only spaces are rejected"""
        with pytest.raises(ValidationError) as exc_info:
            ModelConfig(
                name="   ",
                model="test-model",
                temperature=0.5,
                key="test-key",
                max_tokens=2048
            )
        
        error = exc_info.value.errors()[0]
        assert "Cannot be an empty string" in error["msg"]

    def test_espacos_inicio_fim_sao_removidos(self):
        """Tests that leading and trailing spaces are automatically removed"""
        config = ModelConfig(
            name="  gemini  ",
            model="  test-model  ",
            temperature=0.5,
            key="  test-key  ",
            max_tokens=2048
        )
        
        assert config.name == "gemini"
        assert config.model == "test-model"
        assert config.key == "test-key"

    def test_strings_validas_sao_aceitas(self):
        """Tests that valid strings are accepted"""
        config = ModelConfig(
            name="gemini",
            model="gemini-2.0-flash-exp",
            temperature=0.5,
            key="minha-chave-secreta",
            max_tokens=2048
        )
        
        assert config.name == "gemini"
        assert config.model == "gemini-2.0-flash-exp"
        assert config.key == "minha-chave-secreta"

    @pytest.mark.parametrize("field_name", ["name", "model", "key"])
    def test_todos_campos_string_validam_igual(self, field_name):
        """Tests that name, model and key have the same validation"""
        valid_data = {
            "name": "test-name",
            "model": "test-model",
            "temperature": 0.5,
            "key": "test-key",
            "max_tokens": 2048
        }
        
        # Test with empty string in each field
        valid_data[field_name] = ""
        
        with pytest.raises(ValidationError):
            ModelConfig(**valid_data)


class TestModelConfigTemperatureValidation:
    """Tests for temperature field validation"""

    def test_temperature_negativa_deve_falhar(self):
        """Tests that negative values are rejected"""
        with pytest.raises(ValidationError) as exc_info:
            ModelConfig(
                name="test",
                model="test-model",
                temperature=-0.1,
                key="test-key",
                max_tokens=2048
            )
        
        error = exc_info.value.errors()[0]
        assert "Temperature must be between 0.0 and 1.0" in error["msg"]

    def test_temperature_maior_que_um_deve_falhar(self):
        """Tests that values greater than 1.0 are rejected"""
        with pytest.raises(ValidationError) as exc_info:
            ModelConfig(
                name="test",
                model="test-model",
                temperature=1.5,
                key="test-key",
                max_tokens=2048
            )
        
        error = exc_info.value.errors()[0]
        assert "Temperature must be between 0.0 and 1.0" in error["msg"]

    def test_temperature_zero_e_aceita(self):
        """Tests that 0.0 is a valid value"""
        config = ModelConfig(
            name="test",
            model="test-model",
            temperature=0.0,
            key="test-key",
            max_tokens=2048
        )
        
        assert config.temperature == 0.0

    def test_temperature_um_e_aceita(self):
        """Tests that 1.0 is a valid value"""
        config = ModelConfig(
            name="test",
            model="test-model",
            temperature=1.0,
            key="test-key",
            max_tokens=2048
        )
        
        assert config.temperature == 1.0

    @pytest.mark.parametrize("temperature", [0.0, 0.1, 0.5, 0.7, 0.9, 1.0])
    def test_temperature_valores_validos(self, temperature):
        """Tests that valid values between 0.0 and 1.0 are accepted"""
        config = ModelConfig(
            name="test",
            model="test-model",
            temperature=temperature,
            key="test-key",
            max_tokens=2048
        )
        
        assert config.temperature == float(temperature)

    def test_temperature_aceita_int(self):
        """Tests that integer values are converted to float"""
        config = ModelConfig(
            name="test",
            model="test-model",
            temperature=0,  # int
            key="test-key",
            max_tokens=2048
        )
        
        assert isinstance(config.temperature, float)
        assert config.temperature == 0.0


class TestModelConfigMaxTokensValidation:
    """Tests for max_tokens field validation"""

    def test_max_tokens_zero_deve_falhar(self):
        """Tests that zero is rejected"""
        with pytest.raises(ValidationError) as exc_info:
            ModelConfig(
                name="test",
                model="test-model",
                temperature=0.5,
                key="test-key",
                max_tokens=0
            )
        
        error = exc_info.value.errors()[0]
        assert "max_tokens must be a positive integer" in error["msg"]

    def test_max_tokens_negativo_deve_falhar(self):
        """Tests that negative values are rejected"""
        with pytest.raises(ValidationError) as exc_info:
            ModelConfig(
                name="test",
                model="test-model",
                temperature=0.5,
                key="test-key",
                max_tokens=-1
            )
        
        error = exc_info.value.errors()[0]
        assert "max_tokens must be a positive integer" in error["msg"]

    def test_max_tokens_string_valida_e_converte(self):
        """Tests that string values that represent integers are converted"""
        # Pydantic can convert string "2048" to int 2048
        config = ModelConfig(
            name="test",
            model="test-model",
            temperature=0.5,
            key="test-key",
            max_tokens="2048"  # String that can be converted
        )
        
        assert config.max_tokens == 2048
        assert isinstance(config.max_tokens, int)

    def test_max_tokens_string_invalida_deve_falhar(self):
        """Tests that invalid string values are rejected"""
        with pytest.raises(ValidationError) as exc_info:
            ModelConfig(
                name="test",
                model="test-model",
                temperature=0.5,
                key="test-key",
                max_tokens="not-a-number"
            )
        
        # Pydantic will raise a validation error for non-numeric strings
        assert len(exc_info.value.errors()) > 0

    def test_max_tokens_valor_valido_e_aceito(self):
        """Tests that valid positive integer values are accepted"""
        config = ModelConfig(
            name="test",
            model="test-model",
            temperature=0.5,
            key="test-key",
            max_tokens=2048
        )
        
        assert config.max_tokens == 2048
        assert isinstance(config.max_tokens, int)

    @pytest.mark.parametrize("max_tokens", [1, 100, 512, 1024, 2048, 4096, 8192])
    def test_max_tokens_valores_validos(self, max_tokens):
        """Tests that various valid max_tokens values are accepted"""
        config = ModelConfig(
            name="test",
            model="test-model",
            temperature=0.5,
            key="test-key",
            max_tokens=max_tokens
        )
        
        assert config.max_tokens == max_tokens
        assert isinstance(config.max_tokens, int)


class TestModelsEnv:
    """Tests for the ModelsEnv class"""

    def test_lista_vazia_e_aceita(self):
        """Tests that an empty list of models is accepted (Pydantic default behavior)"""
        models_env = ModelsEnv(models=[])
        assert len(models_env.models) == 0

    def test_lista_valida_de_models_e_aceita(self):
        """Tests that a valid list of models is accepted"""
        models_data = [
            {
                "name": "gemini",
                "model": "gemini-2.0-flash-exp",
                "temperature": 0.7,
                "key": "key1",
                "max_tokens": 2048
            },
            {
                "name": "gpt4",
                "model": "gpt-4",
                "temperature": 0.5,
                "key": "key2",
                "max_tokens": 4096
            }
        ]
        
        models_env = ModelsEnv(models=models_data)
        
        assert len(models_env.models) == 2
        assert models_env.models[0].name == "gemini"
        assert models_env.models[1].name == "gpt4"

    def test_model_invalido_na_lista_deve_falhar(self):
        """Tests that if a model in the list is invalid, the entire validation fails"""
        models_data = [
            {
                "name": "gemini",
                "model": "gemini-2.0-flash-exp",
                "temperature": 0.7,
                "key": "key1",
                "max_tokens": 2048
            },
            {
                "name": "",  # Invalid
                "model": "gpt-4",
                "temperature": 0.5,
                "key": "key2",
                "max_tokens": 4096
            }
        ]
        
        with pytest.raises(ValidationError):
            ModelsEnv(models=models_data)


class TestReadEnvFile:
    """Tests for the read_env_file function"""

    @pytest.fixture
    def temp_env_file(self, tmp_path):
        """Fixture that creates a temporary .env file"""
        env_file = tmp_path / ".env"
        return env_file

    def test_arquivo_inexistente_retorna_dict_vazio(self, tmp_path):
        """Tests that a non-existent file returns an empty dictionary"""
        env_path = tmp_path / "inexistente.env"
        result = read_env_file(env_path)
        
        assert result == {}

    def test_arquivo_vazio_retorna_dict_vazio(self, temp_env_file):
        """Tests that an empty file returns an empty dictionary"""
        temp_env_file.write_text("")
        result = read_env_file(temp_env_file)
        
        assert result == {}

    def test_arquivo_com_variavel_simples(self, temp_env_file):
        """Tests reading a simple KEY=VALUE variable"""
        temp_env_file.write_text("MODELS=teste")
        result = read_env_file(temp_env_file)
        
        assert result["MODELS"] == "teste"

    def test_arquivo_com_variavel_multilinha(self, temp_env_file):
        """Tests reading a multi-line variable"""
        content = """MODELS=[
    {
        "name":"gemini",
        "model":"test"
    }
]"""
        temp_env_file.write_text(content)
        result = read_env_file(temp_env_file)
        
        assert "MODELS" in result
        assert "gemini" in result["MODELS"]
        assert "test" in result["MODELS"]

    def test_arquivo_com_comentarios_e_ignorados(self, temp_env_file):
        """Tests that comment lines are ignored"""
        content = """# Comment
MODELS=teste
# Another comment"""
        temp_env_file.write_text(content)
        result = read_env_file(temp_env_file)
        
        assert result["MODELS"] == "teste"
        assert len(result) == 1

    def test_arquivo_com_aspas_removidas(self, temp_env_file):
        """Tests that quotes are removed from values"""
        temp_env_file.write_text('MODELS="teste"')
        result = read_env_file(temp_env_file)
        
        assert result["MODELS"] == "teste"

    def test_arquivo_com_aspas_simples_removidas(self, temp_env_file):
        """Tests that single quotes are removed from values"""
        temp_env_file.write_text("MODELS='teste'")
        result = read_env_file(temp_env_file)
        
        assert result["MODELS"] == "teste"


class TestIntegrationConfig:
    """Integration tests for the complete flow"""

    @pytest.fixture
    def valid_models_json(self):
        """Fixture with valid JSON of models"""
        return [
            {
                "name": "gemini",
                "model": "gemini-2.0-flash-exp",
                "temperature": 0.7,
                "key": "chave-gemini",
                "max_tokens": 2048
            },
            {
                "name": "gpt4",
                "model": "gpt-4",
                "temperature": 0.5,
                "key": "chave-gpt4",
                "max_tokens": 4096
            }
        ]

    def test_fluxo_completo_validacao_sucesso(self, valid_models_json):
        """Tests the complete validation flow with valid data"""
        models_env = ModelsEnv(models=valid_models_json)
        
        assert len(models_env.models) == 2
        assert models_env.models[0].name == "gemini"
        assert models_env.models[0].temperature == 0.7
        assert models_env.models[1].name == "gpt4"
        assert models_env.models[1].temperature == 0.5

    def test_fluxo_completo_com_espacos_removidos(self):
        """Tests that spaces are removed in the complete flow"""
        models_data = [
            {
                "name": "  gemini  ",
                "model": "  gemini-2.0  ",
                "temperature": 0.7,
                "key": "  chave  ",
                "max_tokens": 2048
            }
        ]
        
        models_env = ModelsEnv(models=models_data)
        
        assert models_env.models[0].name == "gemini"
        assert models_env.models[0].model == "gemini-2.0"
        assert models_env.models[0].key == "chave"

    def test_fluxo_completo_com_temperature_fora_range_falha(self, valid_models_json):
        """Tests that temperature outside the range causes validation failure"""
        valid_models_json[0]["temperature"] = 1.5
        
        with pytest.raises(ValidationError) as exc_info:
            ModelsEnv(models=valid_models_json)
        
        error = exc_info.value.errors()[0]
        assert "Temperature must be between 0.0 and 1.0" in error["msg"]

