import boto3
from cryptography.fernet import Fernet
import datetime
import hashlib

# Function to encrypt and the filename to save it as
function_file = 'create_vstrt_script.py'  # The Python file containing your function
output_file = 'create_vstrt_script.enc'   # The encrypted output filename
dek_file = 'encryptedcreate_vstrt_script_dek.bin'  # The encrypted DEK output filename
function_name = 'create_vstrt_script'  # Base name for signature file

# Generate a new Fernet key (DEK)
dek = Fernet.generate_key()
cipher = Fernet(dek)

# Encrypt the Python function file
with open(function_file, 'rb') as file:
    file_data = file.read()
encrypted_data = cipher.encrypt(file_data)

# Save the encrypted data to a file
with open(output_file, 'wb') as encrypted_file:
    encrypted_file.write(encrypted_data)

# After encrypting the function file:
# Calculate the signature for the original function
with open(function_file, 'rb') as file:
    function_data = file.read()
    signature = hashlib.sha256(function_data).digest()

# Save the signature to a file
signature_file = f"{function_name}_signature.bin"
with open(signature_file, 'wb') as sig_file:
    sig_file.write(signature)
print(f"Signature saved to {signature_file}")

# Cognito Identity Pool ID for us-west-1 region
IDENTITY_POOL_ID = 'us-west-1:8bf8af75-1ff3-4dea-aeec-d318ef66e315'
# AWS Region
REGION = 'us-west-1'
# Your KMS Key ID (Replace with your actual KMS Key ID)
KMS_KEY_ID = 'mrk-fd8ed859d59e4bedad286986b541db0d'
# Time before credentials expiration to refresh them
EXPIRATION_THRESHOLD = datetime.timedelta(minutes=5)
temporary_credentials = None
credentials_expiration = None

def get_temporary_credentials():
    global temporary_credentials, credentials_expiration
    cognito = boto3.client('cognito-identity', region_name=REGION)
    response = cognito.get_id(IdentityPoolId=IDENTITY_POOL_ID)
    identity_id = response['IdentityId']
    credentials_response = cognito.get_credentials_for_identity(IdentityId=identity_id)
    temporary_credentials = credentials_response['Credentials']
    credentials_expiration = temporary_credentials['Expiration']

def refresh_credentials_if_needed():
    global temporary_credentials, credentials_expiration
    if not temporary_credentials or datetime.datetime.now(datetime.timezone.utc) + EXPIRATION_THRESHOLD > credentials_expiration:
        get_temporary_credentials()

# Ensure credentials are up to date
refresh_credentials_if_needed()

# Initialize the KMS client with temporary credentials
kms_client = boto3.client('kms', region_name=REGION,
                          aws_access_key_id=temporary_credentials['AccessKeyId'],
                          aws_secret_access_key=temporary_credentials['SecretKey'],
                          aws_session_token=temporary_credentials['SessionToken'])

# Encrypt the DEK using your KMS key
encrypted_dek_response = kms_client.encrypt(KeyId=KMS_KEY_ID, Plaintext=dek)
encrypted_dek = encrypted_dek_response['CiphertextBlob']

# Save the encrypted DEK to a file for later use
with open(dek_file, 'wb') as dek_file:
    dek_file.write(encrypted_dek)

print(f"Function {function_file} encrypted and saved to {output_file}")
print(f"Encrypted DEK saved to {dek_file}")