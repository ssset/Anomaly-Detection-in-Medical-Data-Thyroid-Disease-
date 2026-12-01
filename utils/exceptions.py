class PatientDataException(Exception):
    'Base patient exception class.'


class MissingPatientFeatures(PatientDataException):
    def __init__(self, feature):
        message = f'Ошибка в данных пациента ({feature})'

        super().__init__(message)

